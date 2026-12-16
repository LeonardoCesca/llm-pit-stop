"""Adapters for application-owned text streams and the optional LiteLLM SDK."""

import asyncio
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable
from inspect import isawaitable
from typing import Generic, Protocol, TypeVar

from .contracts import TextStream


_Item = TypeVar("_Item")
_StreamFactory = Callable[[str], AsyncIterable[_Item] | Awaitable[AsyncIterable[_Item]]]
_Close = Callable[[], Awaitable[None]]


async def _open_iterable(
    factory: _StreamFactory[_Item], prompt: str
) -> tuple[AsyncIterable[_Item], _Close | None]:
    source = factory(prompt)
    if isawaitable(source):
        source = await source
    close = getattr(source, "aclose", None)
    if close is not None:
        return source, close
    iterator = aiter(source)
    return iterator, getattr(iterator, "aclose", None)


class AsyncIterableAdapter:
    """Open a fresh text iterable from a synchronous or asynchronous factory."""

    def __init__(self, factory: _StreamFactory[str]) -> None:
        self._factory = factory

    async def open(self, prompt: str) -> TextStream:
        source, close = await _open_iterable(self._factory, prompt)
        return TextStream(source, close)


class EventStreamAdapter(Generic[_Item]):
    """Extract visible text from an application-owned async stream of SDK events.

    Return a string from text_from_event to capture it, or None to skip the event.
    A source or iterator with aclose keeps its local cleanup callback.
    """

    def __init__(
        self,
        factory: _StreamFactory[_Item],
        *,
        text_from_event: Callable[[_Item], str | None],
    ) -> None:
        self._factory = factory
        self._text_from_event = text_from_event

    async def open(self, prompt: str) -> TextStream:
        events, close = await _open_iterable(self._factory, prompt)
        return TextStream(self._text_chunks(events), close)

    async def _text_chunks(self, events: AsyncIterable[_Item]) -> AsyncIterator[str]:
        async for event in events:
            text = self._text_from_event(event)
            if text is not None:
                yield text
            else:
                # A buffered run of metadata events must still allow interruption.
                await asyncio.sleep(0)


class _Delta(Protocol):
    @property
    def content(self) -> str | None: ...


class _Choice(Protocol):
    @property
    def index(self) -> int: ...

    @property
    def delta(self) -> _Delta: ...


class _Event(Protocol):
    @property
    def choices(self) -> list[_Choice]: ...


class LiteLLMAdapter:
    """Capture the first completion's visible text deltas through LiteLLM."""

    def __init__(
        self,
        model: str,
        *,
        max_completion_tokens: int | None = None,
        reasoning_effort: str | None = None,
        api_base: str | None = None,
        api_key: str | None = None,
        on_finish_reason: Callable[[str], None] | None = None,
    ) -> None:
        self._model = model
        self._max_completion_tokens = max_completion_tokens
        self._reasoning_effort = reasoning_effort
        self._api_base = api_base
        self._api_key = api_key
        self._on_finish_reason = on_finish_reason

    async def open(self, prompt: str) -> TextStream:
        try:
            from litellm import acompletion
        except ModuleNotFoundError as error:
            if error.name != "litellm":
                raise
            raise RuntimeError("Install llm-pit-stop[litellm] to use LiteLLMAdapter") from None

        options: dict[str, str | bool] = {"no-log": True}
        if self._reasoning_effort is not None:
            options["reasoning_effort"] = self._reasoning_effort
        if self._api_base is not None:
            options["api_base"] = self._api_base
        if self._api_key is not None:
            options["api_key"] = self._api_key
        stream = await acompletion(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            stream=True,
            n=1,
            num_retries=0,
            max_retries=0,
            fallbacks=[],
            max_completion_tokens=self._max_completion_tokens,
            **options,
        )
        return TextStream(self._text_chunks(stream), getattr(stream, "aclose", None))

    async def _text_chunks(self, events: AsyncIterable[_Event]) -> AsyncIterator[str]:
        async for event in events:
            # Usage-only, role-only and tool-call events may have no visible text.
            await asyncio.sleep(0)
            for choice in event.choices:
                if choice.index != 0:
                    continue
                if self._on_finish_reason is not None:
                    reason = getattr(choice, "finish_reason", None)
                    if isinstance(reason, str):
                        self._on_finish_reason(reason)
                content = choice.delta.content
                if content is not None:
                    yield content
