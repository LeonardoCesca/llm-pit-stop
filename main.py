import asyncio
import os

from llm_pit_stop import Breakpoint, LiteLLMAdapter


async def main():
    session = Breakpoint(LiteLLMAdapter(os.environ["LLM_PIT_STOP_LIVE_MODEL"]))
    try:
        await session.start("Liste os meses do ano.")
        async with asyncio.timeout(30):
            while session.status().worker_pending and not session.get_response():
                await asyncio.sleep(0.05)
        await session.pause()
        print(session.get_response())
        print(session.status())
    finally:
        await session.cancel()


asyncio.run(main())