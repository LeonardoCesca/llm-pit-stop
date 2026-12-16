"""Read usage directly from Groq for the manual benchmark."""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass

from llm_pit_stop import TextStream


@dataclass
class GroqUsage:
    request_id: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class GroqMeasurementAdapter:
    def __init__(
        self,
        model: str,
        *,
        api_key: str,
        max_tokens: int,
        reasoning_effort: str | None,
        usage: GroqUsage,
        on_finish_reason: Callable[[str], None],
    ) -> None:
        self._model = model.removeprefix("groq/")
        self._api_key = api_key
        self._max_tokens = max_tokens
        self._reasoning_effort = reasoning_effort
        self._usage = usage
        self._on_finish_reason = on_finish_reason

    async def open(self, prompt: str) -> TextStream:
        from groq import AsyncGroq

        client = AsyncGroq(api_key=self._api_key, max_retries=0)
        options = {}
        if self._reasoning_effort is not None:
            options["reasoning_effort"] = self._reasoning_effort
        try:
            stream = await client.chat.completions.create(
                model=self._model,
                messages=[{"role": "user", "content": prompt}],
                stream=True,
                max_completion_tokens=self._max_tokens,
                **options,
            )
        except (Exception, asyncio.CancelledError):
            await client.close()
            raise

        async def chunks():
            async for event in stream:
                metadata = event.x_groq
                if metadata is not None and metadata.id:
                    self._usage.request_id = metadata.id
                usage = event.usage or (metadata.usage if metadata is not None else None)
                if usage is not None:
                    self._usage.prompt_tokens = usage.prompt_tokens
                    self._usage.completion_tokens = usage.completion_tokens
                    self._usage.total_tokens = usage.total_tokens
                if metadata is not None and metadata.error:
                    raise RuntimeError("Groq reported an interrupted stream.")
                for choice in event.choices:
                    if choice.index != 0:
                        continue
                    if choice.finish_reason is not None:
                        self._on_finish_reason(choice.finish_reason)
                    if choice.delta.content is not None:
                        yield choice.delta.content

        async def close() -> None:
            try:
                await stream.close()
            finally:
                await client.close()

        return TextStream(chunks(), close)
