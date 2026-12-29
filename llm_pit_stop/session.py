"""Capture a single streamed response on the caller's event loop."""

import asyncio
import math

from .otel import Telemetry, operation
from .recording import Recording, _Recorder
from .contracts import (
    Adapter,
    FailureReason,
    SessionState,
    SessionStatus,
    TextStream,
    TransportState,
)


class Breakpoint:
    def __init__(
        self,
        adapter: Adapter,
        *,
        max_response_bytes: int = 1024 * 1024,
        cancel_timeout: float = 1.0,
        record: bool = False,
        telemetry: Telemetry | None = None,
    ) -> None:
        if type(max_response_bytes) is not int or max_response_bytes <= 0:
            raise ValueError("max_response_bytes must be a positive integer")
        if not math.isfinite(cancel_timeout) or cancel_timeout < 0:
            raise ValueError("cancel_timeout must be finite and non-negative")

        if type(record) is not bool:
            raise TypeError("record must be a boolean")
        self._record = record
        self._telemetry = telemetry
        self._observer = None
        self._recorder: _Recorder | None = None
        self._snapshot: Recording | None = None
        self._finished = asyncio.Event()
        self._adapter = adapter
        self._max_response_bytes = max_response_bytes
        self._cancel_timeout = cancel_timeout
        self._buffer = bytearray()
        self._state = SessionState.READY
        self._transport = TransportState.NOT_OPENED
        self._failure: FailureReason | None = None
        self._stream: TextStream | None = None
        self._worker: asyncio.Task[None] | None = None
        self._cleanup: asyncio.Task[None] | None = None

    async def start(self, prompt: str) -> None:
        if self._state is not SessionState.READY:
            raise RuntimeError("start requires a READY session")
        if self._record:
            self._recorder = _Recorder(self._max_response_bytes)
        if self._telemetry is not None:
            self._observer = operation(self._telemetry, "session", guard="breakpoint")
        self._chunks = 0
        self._state = SessionState.RUNNING
        self._worker = asyncio.create_task(self._capture(prompt))

    async def wait(self) -> SessionStatus:
        """Wait for capture to stop. Cleanup can still be pending."""
        if self._state is SessionState.READY:
            raise RuntimeError("start the session first")
        await self._finished.wait()
        return self.status()

    def recording(self) -> Recording:
        if self._snapshot is None:
            raise RuntimeError("use record=True and wait for capture to stop")
        return self._snapshot

    def _finish(self, state: SessionState) -> None:
        self._state = state
        if self._recorder is not None:
            self._snapshot = self._recorder.snapshot(state, self._failure)
            self._recorder = None
        if self._observer is not None:
            if self._snapshot is not None:
                self._observer.measure("recordings", state=state.value)
                self._observer.measure("recording.size", len(self._buffer))
            self._observer.finish(state.value, chunks=self._chunks)
            self._observer = None
        self._finished.set()

    async def pause(self) -> None:
        if self._state is SessionState.READY:
            raise RuntimeError("pause requires a started session")
        if self._state is SessionState.RUNNING:
            self._stop_capture(SessionState.PAUSED)

    async def cancel(self) -> None:
        if self._state is SessionState.RUNNING:
            self._stop_capture(SessionState.CANCELLED)
        elif self._state in (SessionState.READY, SessionState.PAUSED):
            self._finish(SessionState.CANCELLED)

        pending = self._cleanup or self._worker
        if pending is not None and not pending.done():
            # Keep cleanup alive after the deadline or cancellation of this caller.
            await asyncio.wait((pending,), timeout=self._cancel_timeout)

    def get_response(self) -> str:
        return self._buffer.decode("utf-8")

    def status(self) -> SessionStatus:
        return SessionStatus(
            state=self._state,
            transport=self._transport,
            failure=self._failure,
            response_bytes=len(self._buffer),
            worker_pending=self._worker is not None and not self._worker.done(),
            close_pending=self._cleanup is not None and not self._cleanup.done(),
        )

    def _stop_capture(self, state: SessionState) -> None:
        self._finish(state)
        assert self._worker is not None
        self._worker.cancel()
        if self._transport is not TransportState.NOT_OPENED:
            self._request_close()

    def _request_close(self) -> None:
        if self._cleanup is None:
            assert self._worker is not None
            self._transport = TransportState.CLOSE_REQUESTED
            self._cleanup = asyncio.create_task(self._close(self._worker))

    async def _capture(self, prompt: str) -> None:
        # Defer opening even when the loop uses an eager task factory.
        await asyncio.sleep(0)
        self._transport = TransportState.OPENING
        try:
            stream = await self._adapter.open(prompt)
            if not isinstance(stream, TextStream):
                raise TypeError("Adapter.open must return a TextStream")
            self._stream = stream
            if self._state is not SessionState.RUNNING:
                return
            self._transport = TransportState.OPEN
            async for fragment in stream.chunks:
                if self._state is not SessionState.RUNNING:
                    return
                self._accept(fragment)
                if self._state is SessionState.FAILED:
                    return
                # A buffered iterator can yield without letting other tasks run.
                await asyncio.sleep(0)
            if self._state is SessionState.RUNNING:
                self._finish(SessionState.COMPLETED)
        except (Exception, asyncio.CancelledError):
            if self._state is SessionState.RUNNING:
                self._fail(FailureReason.PROVIDER_ERROR)
        finally:
            if self._stream is not None:
                self._request_close()
            elif self._transport is TransportState.OPENING:
                self._transport = TransportState.UNKNOWN

    def _accept(self, fragment: str) -> None:
        self._chunks += 1
        if not isinstance(fragment, str):
            self._fail(FailureReason.INVALID_FRAGMENT)
            return
        remaining = self._max_response_bytes - len(self._buffer)
        if len(fragment) > remaining:
            self._fail(FailureReason.BUFFER_LIMIT)
            return
        try:
            encoded = fragment.encode("utf-8")
        except UnicodeEncodeError:
            self._fail(FailureReason.INVALID_FRAGMENT)
            return
        if len(encoded) > remaining:
            self._fail(FailureReason.BUFFER_LIMIT)
            return
        if self._recorder is not None:
            try:
                self._recorder.append(fragment)
            except BufferError:
                self._fail(FailureReason.BUFFER_LIMIT)
                return
        self._buffer.extend(encoded)

    def _fail(self, reason: FailureReason) -> None:
        self._failure = reason
        self._finish(SessionState.FAILED)

    async def _close(self, worker: asyncio.Task[None]) -> None:
        # Async generators and SDK streams may reject closing during a read.
        await asyncio.wait((worker,))
        stream = self._stream
        self._stream = None
        if stream is None or stream.close is None:
            self._transport = TransportState.UNKNOWN
            return
        try:
            await stream.close()
        except (Exception, asyncio.CancelledError):
            self._transport = TransportState.CLOSE_FAILED
        else:
            self._transport = TransportState.CLOSED
