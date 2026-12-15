"""Adapters for application-owned text streams and the optional LiteLLM SDK."""

import asyncio
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable
from inspect import isawaitable
from typing import Protocol

from .contracts import TextStream


class AsyncIterableAdapter:
    """Open a fresh text iterable from a synchronous or asynchronous factory."""

    def __init__(
        self,
        factory: Callable[[str], AsyncIterable[str] | Awaitable[AsyncIterable[str]]],
    ) -> None:
        self._factory = factory

    async def open(self, prompt: str) -> TextStream:
        source = self._factory(prompt)
        if isawaitable(source):
            source = await source
        close = getattr(source, "aclose", None)
        if close is not None:
            return TextStream(source, close)
        iterator = aiter(source)
        return TextStream(iterator, getattr(iterator, "aclose", None))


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

    def __init__(self, model: str, *, max_completion_tokens: int | None = None) -> None:
        self._model = model
        self._max_completion_tokens = max_completion_tokens

    async def open(self, prompt: str) -> TextStream:
        try:
            from litellm import acompletion
        except ModuleNotFoundError as error:
            if error.name != "litellm":
                raise
            raise RuntimeError("Install llm-breakpoint[litellm] to use LiteLLMAdapter") from None

        stream = await acompletion(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            stream=True,
            n=1,
            num_retries=0,
            max_retries=0,
            fallbacks=[],
            max_completion_tokens=self._max_completion_tokens,
            **{"no-log": True},
        )
        return TextStream(self._text_chunks(stream), getattr(stream, "aclose", None))

    @staticmethod
    async def _text_chunks(events: AsyncIterable[_Event]) -> AsyncIterator[str]:
        async for event in events:
            # Usage-only, role-only and tool-call events may have no visible text.
            await asyncio.sleep(0)
            for choice in event.choices:
                if choice.index != 0:
                    continue
                content = choice.delta.content
                if content is not None:
                    yield content
