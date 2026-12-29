"""Offline demonstration of local and remote outcomes with fake providers."""
import asyncio
from types import SimpleNamespace

from llm_pit_stop import Guard
from llm_pit_stop.cancellation import openai_background, vllm_abort


class Client:
    def with_options(self, *, max_retries):
        return SimpleNamespace(responses=self)

    async def cancel(self, identifier):
        return SimpleNamespace(id=identifier, status="cancelled")


async def main():
    async def abort(identifier):
        return None

    async def stream():
        for part in ("Order accepted", " [EN", "D] hidden"):
            yield part

    response = SimpleNamespace(id="resp_demo", background=True)
    for label, hook in [
        ("Local", None),
        ("OpenAI fixture", openai_background(Client(), response)),
        ("vLLM fixture", vllm_abort(SimpleNamespace(abort=abort), "demo")),
    ]:
        async with Guard.text(stop_at=" [END]").awrap(stream(), cancel_remote=hook) as session:
            approved = "".join([chunk async for chunk in session])
        print(label, repr(approved), session.report.local_close, session.report.remote_cancel)


if __name__ == "__main__":
    asyncio.run(main())
