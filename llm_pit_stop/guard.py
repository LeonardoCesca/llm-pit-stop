"""Provider-independent stream guards and their transport drivers."""

import asyncio
import math
from collections.abc import AsyncIterable, Awaitable, Callable, Iterable
from contextlib import contextmanager
from inspect import isawaitable, iscoroutinefunction
from time import perf_counter
from typing import TYPE_CHECKING

from .otel import Telemetry, operation
from .contracts import Adapter
from .cancellation import _SyncCancel
from .decision import DecisionEngine, SemanticMode
from .decoders import Decoder, JsonLinesDecoder
from .guard_engine import GuardEvent, GuardReport, GuardState, RemoteCancel, _Engine, _READ, _STOP
from .markers import TextDecoder
from .rules import Action, Rule

if TYPE_CHECKING:
    from .semantic import SemanticEvent, SemanticGuard


Chunk = str | bytes
Output = str | dict
RemoteHook = Callable[[], bool | None | Awaitable[bool | None]]
UsageHook = Callable[[], int | None]


def _timeout(value: float | None) -> None:
    if value is not None and (
        isinstance(value, bool) or not isinstance(value, (float, int))
        or not math.isfinite(value) or value <= 0
    ):
        raise ValueError("timeouts must be finite and positive")


class Guard:
    """Reusable configuration. The decoder factory creates isolated state per wrap."""

    def __init__(
        self, decoder_factory: Callable[[], Decoder], /, *,
        rules: Iterable[Rule] = (), history_bytes: int = 0,
        on_record: Callable[[dict], None] | None = None,
        on_event: Callable[[GuardEvent], None] | None = None,
        telemetry: Telemetry | None = None,
        marker_action: Action | str = Action.CANCEL,
    ):
        if type(history_bytes) is not int or history_bytes < 0:
            raise ValueError("history_bytes must be a nonnegative integer")
        self._factory = decoder_factory
        self._rules = tuple(rules)
        self._history_bytes = history_bytes
        self._on_record = on_record
        self._on_event = on_event
        self._telemetry = telemetry
        self._action = Action(marker_action)
        if self._action is Action.CONTINUE:
            raise ValueError("marker action must be PAUSE or CANCEL")

    @classmethod
    def text(
        cls, *, stop_at: str | list[str], match: str = "literal", ignore_case: bool = False,
        include_match: bool = False, action: Action | str = Action.CANCEL,
        on_event: Callable[[GuardEvent], None] | None = None,
        telemetry: Telemetry | None = None,
    ) -> "Guard":
        return cls(
            TextDecoder.create(
                stop_at=stop_at, match=match, ignore_case=ignore_case, include_match=include_match
            ),
            marker_action=action, on_event=on_event, telemetry=telemetry,
        )

    @classmethod
    def jsonl(
        cls, *, rules: Iterable[Rule] = (), max_record_bytes: int = 65_536,
        history_bytes: int = 0, on_record: Callable[[dict], None] | None = None,
        on_event: Callable[[GuardEvent], None] | None = None,
        telemetry: Telemetry | None = None,
    ) -> "Guard":
        if type(max_record_bytes) is not int or max_record_bytes <= 0:
            raise ValueError("max_record_bytes must be a positive integer")
        return cls(
            lambda: JsonLinesDecoder(max_record_bytes), rules=rules, history_bytes=history_bytes,
            on_record=on_record, on_event=on_event, telemetry=telemetry,
        )

    @classmethod
    def semantic(
        cls, *, engine: DecisionEngine, question: str, context: str = "",
        model: str | None = None, checkpoint: str = "line", threshold: float = 0.95,
        action: Action | str = Action.PAUSE, mode: SemanticMode | str = SemanticMode.SHADOW,
        max_checks: int = 8, timeout_ms: int = 1500, max_unit_bytes: int = 16_384,
        max_record_bytes: int = 65_536,
        max_context_bytes: int = 8192, max_question_bytes: int = 2048,
        max_buffer_bytes: int = 1_048_576, rules: Iterable[Rule] = (),
        redact: Callable[[str, str], tuple[str, str]] | None = None,
        on_decision: Callable[["SemanticEvent"], None] | None = None,
        on_event: Callable[[GuardEvent], None] | None = None,
        telemetry: Telemetry | None = None,
    ) -> "SemanticGuard":
        """Evaluate complete text units asynchronously before delivery."""
        from .semantic import SemanticGuard

        return SemanticGuard(
            engine=engine, model=model, context=context, question=question, checkpoint=checkpoint,
            threshold=threshold, action=action, mode=mode, max_checks=max_checks, timeout_ms=timeout_ms,
            max_unit_bytes=max_unit_bytes, max_record_bytes=max_record_bytes,
            max_context_bytes=max_context_bytes, max_question_bytes=max_question_bytes,
            max_buffer_bytes=max_buffer_bytes,
            rules=rules, redact=redact, on_decision=on_decision, on_event=on_event, telemetry=telemetry,
        )

    def wrap(
        self, source: Iterable[Chunk] | AsyncIterable[Chunk], *,
        cancel_remote: RemoteHook | None = None, provider_output_tokens: UsageHook | None = None,
        read_timeout: float | None = None, cleanup_timeout: float = 1.0,
    ) -> "GuardSession | AsyncGuardSession":
        """Own the source until completion, cancellation or context exit."""
        _timeout(read_timeout)
        _timeout(cleanup_timeout)
        engine = _Engine(
            self._factory(), self._rules, self._action, self._history_bytes,
            self._on_record, self._on_event,
        )
        if isinstance(source, AsyncIterable):
            session = AsyncGuardSession(
                engine, source, cancel_remote, provider_output_tokens, read_timeout, cleanup_timeout
            )
        else:
            if read_timeout is not None:
                raise ValueError("read_timeout requires an async source")
            session = GuardSession(engine, source, cancel_remote, provider_output_tokens)
        if self._telemetry is not None:
            kind = "text" if isinstance(engine._decoder, TextDecoder) else (
                "jsonl" if isinstance(engine._decoder, JsonLinesDecoder) else "custom"
            )
            engine.observer = operation(self._telemetry, "session", guard=kind)
        return session

    def awrap(
        self, source: AsyncIterable[Chunk], *,
        cancel_remote: RemoteHook | None = None, provider_output_tokens: UsageHook | None = None,
        read_timeout: float | None = None, cleanup_timeout: float = 1.0,
    ) -> "AsyncGuardSession":
        """Wrap an asynchronous source explicitly."""
        if not isinstance(source, AsyncIterable):
            raise TypeError("awrap requires an async source")
        return self.wrap(
            source, cancel_remote=cancel_remote, provider_output_tokens=provider_output_tokens,
            read_timeout=read_timeout, cleanup_timeout=cleanup_timeout,
        )

    def wrap_adapter(
        self, adapter: Adapter, prompt: str, *,
        cancel_remote: RemoteHook | None = None, provider_output_tokens: UsageHook | None = None,
        read_timeout: float | None = None, cleanup_timeout: float = 1.0,
    ) -> "AsyncGuardSession":
        """Open the existing Adapter on the first read, with no restart on resume."""
        return self.wrap(
            _AdapterSource(adapter, prompt), cancel_remote=cancel_remote,
            provider_output_tokens=provider_output_tokens, read_timeout=read_timeout,
            cleanup_timeout=cleanup_timeout,
        )


class _AdapterSource:
    def __init__(self, adapter: Adapter, prompt: str):
        self._adapter = adapter
        self._prompt = prompt
        self._stream = None
        self._iterator = None

    def __aiter__(self):
        return self

    async def __anext__(self) -> Chunk:
        if self._iterator is None:
            stream = self._stream = await self._adapter.open(self._prompt)
            self._iterator = aiter(stream.chunks)
        return await anext(self._iterator)

    async def aclose(self) -> bool:
        if self._stream is not None:
            close = self._stream.close or getattr(self._iterator, "aclose", None)
            if close is not None:
                await close()
                return True
        return False


class _Session:
    def __init__(self, engine: _Engine, remote: RemoteHook | None, usage: UsageHook | None):
        self._engine = engine
        self._remote = remote
        self._usage = usage
        self._active = False

    @property
    def report(self) -> GuardReport:
        return self._engine.report

    @property
    def history(self) -> tuple[dict, ...]:
        return self._engine.history

    @property
    def partial(self) -> Chunk:
        """Return undecided input explicitly, including after a transport error."""
        return self._engine.partial

    @contextmanager
    def _operation(self):
        if self._active:
            raise RuntimeError("a guard session supports one operation at a time")
        self._active = True
        try:
            yield
        finally:
            self._active = False

    def resume(self, *, approve: bool | None = None) -> None:
        """Resume text, or explicitly approve/discard a paused JSON record."""
        with self._operation():
            self._engine.resume(approve)

    def _remote_result(self, result: bool | None) -> None:
        if result is True:
            self._engine.remote = RemoteCancel.CONFIRMED
        elif result is None or result is False:
            self._engine.remote = RemoteCancel.REQUESTED
        else:
            self._engine.remote = RemoteCancel.FAILED

    def _remote_timing(self, started: float) -> None:
        if self._engine.observer is not None:
            self._engine.observer.measure(
                "remote_cancel.duration", perf_counter() - started,
                status=self._engine.remote.value,
            )

    def _complete_cleanup(self) -> None:
        if self._usage is not None:
            try:
                tokens = self._usage()
                if type(tokens) is int and tokens >= 0:
                    self._engine.tokens = tokens
            except Exception:
                pass
        self._engine.cleaned()


class GuardSession(_Session):
    """Pull-based synchronous session. Use a context for early loop exits."""

    def __init__(self, engine, source, remote, usage):
        super().__init__(engine, remote, usage)
        self._iterator = iter(source)
        self._close = getattr(self._iterator, "close", None) or getattr(source, "close", None)
        self._cleaned = False

    def __iter__(self):
        return self

    def __next__(self) -> Output:
        with self._operation():
            while (output := self._engine.step()) is _READ:
                try:
                    chunk = next(self._iterator)
                except StopIteration:
                    self._engine.eof()
                except Exception:
                    self._engine.error("TRANSPORT_ERROR", keep_partial=True)
                else:
                    self._engine.feed(chunk)
            if self._engine.terminal:
                self._cleanup()
            if output is _STOP:
                raise StopIteration
            return output

    def _cleanup(self) -> None:
        if self._cleaned:
            return
        self._cleaned = True
        if self._remote is not None and self._engine.state is not GuardState.COMPLETED:
            started = perf_counter()
            try:
                if iscoroutinefunction(self._remote):
                    raise TypeError("async cancellation requires an async session")
                result = self._remote()
                if isawaitable(result):
                    if asyncio.iscoroutine(result):
                        result.close()
                    raise TypeError("synchronous sessions require a synchronous cancel hook")
                self._remote_result(result)
            except (Exception, asyncio.CancelledError):
                self._engine.remote = RemoteCancel.FAILED
            finally:
                self._remote_timing(started)
        try:
            if self._close is not None:
                self._close()
        except Exception:
            self._engine.local_close = "FAILED"
        else:
            self._engine.local_close = "CLOSED" if self._close is not None else "UNSUPPORTED"
        finally:
            self._iterator = iter(())
            self._close = None
            self._complete_cleanup()

    def cancel(self) -> None:
        with self._operation():
            self._engine.cancel("USER_CANCEL")
            self._cleanup()

    close = cancel

    def __enter__(self) -> "GuardSession":
        return self

    def __exit__(self, *exc) -> None:
        self.cancel()


class AsyncGuardSession(_Session):
    """Pull-based async session with cancellation-safe terminal cleanup."""

    def __init__(
        self, engine, source, remote, usage, read_timeout, cleanup_timeout, *, before_delivery=None
    ):
        super().__init__(engine, remote, usage)
        self._iterator = aiter(source)
        self._adapter_source = isinstance(source, _AdapterSource)
        self._close = getattr(self._iterator, "aclose", None) or getattr(source, "aclose", None)
        self._read_timeout = read_timeout
        self._cleanup_timeout = cleanup_timeout
        self._cleanup_task: asyncio.Task | None = None
        self._before_delivery = before_delivery

    def __aiter__(self):
        return self

    async def __anext__(self) -> Output:
        with self._operation():
            try:
                while (output := self._engine.step()) is _READ:
                    try:
                        async with asyncio.timeout(self._read_timeout):
                            chunk = await anext(self._iterator)
                    except StopAsyncIteration:
                        self._engine.eof()
                    except TimeoutError:
                        self._engine.error("READ_TIMEOUT", keep_partial=True)
                    except Exception:
                        self._engine.error("TRANSPORT_ERROR", keep_partial=True)
                    else:
                        self._engine.feed(chunk)
                if self._before_delivery is not None:
                    output = await self._before_delivery(output)
                if self._engine.terminal:
                    await self._cleanup()
                if output is _STOP:
                    raise StopAsyncIteration
                return output
            except asyncio.CancelledError:
                self._engine.cancel("EXTERNAL_CANCEL")
                await self._cleanup_after_cancel()
                raise

    async def _cleanup(self) -> None:
        if self._cleanup_task is None:
            self._cleanup_task = asyncio.create_task(self._close_transport())
        await asyncio.shield(self._cleanup_task)

    async def _cleanup_after_cancel(self) -> None:
        while self._cleanup_task is None or not self._cleanup_task.done():
            try:
                await self._cleanup()
            except asyncio.CancelledError:
                continue

    async def _close_transport(self) -> None:
        if self._remote is not None and self._engine.state is not GuardState.COMPLETED:
            started = perf_counter()
            try:
                async with asyncio.timeout(self._cleanup_timeout):
                    if isinstance(self._remote, _SyncCancel):
                        raise TypeError("async sessions require an async provider client")
                    result = self._remote()
                    if isawaitable(result):
                        result = await result
                self._remote_result(result)
            except (Exception, asyncio.CancelledError):
                self._engine.remote = RemoteCancel.FAILED
            finally:
                self._remote_timing(started)
        available = self._close is not None
        try:
            if self._close is not None:
                async with asyncio.timeout(self._cleanup_timeout):
                    result = await self._close()
                if self._adapter_source:
                    available = result
        except (Exception, asyncio.CancelledError):
            self._engine.local_close = "FAILED"
        else:
            self._engine.local_close = "CLOSED" if available else "UNSUPPORTED"
        finally:
            self._iterator = self._close = None
            self._complete_cleanup()

    async def cancel(self) -> None:
        with self._operation():
            self._engine.cancel("USER_CANCEL")
            try:
                await self._cleanup()
            except asyncio.CancelledError:
                await self._cleanup_after_cancel()
                raise

    aclose = cancel

    async def __aenter__(self) -> "AsyncGuardSession":
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> None:
        if isinstance(exc, asyncio.CancelledError):
            self._engine.cancel("EXTERNAL_CANCEL")
        await self.cancel()
