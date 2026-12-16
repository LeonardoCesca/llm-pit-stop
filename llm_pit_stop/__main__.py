"""Demonstrate partial response capture with python -m llm_pit_stop."""

import asyncio

from .adapters import AsyncIterableAdapter
from .session import Breakpoint


async def main() -> None:
    reading_tail = asyncio.Event()

    async def stream(prompt: str):
        yield f"{prompt}\n"
        yield "Primeira parte da resposta."
        reading_tail.set()
        await asyncio.Future()
        yield "Trecho posterior."

    session = Breakpoint(AsyncIterableAdapter(stream))
    try:
        await session.start("Análise")
        await reading_tail.wait()
        await session.pause()
        print(session.get_response())
        status = session.status()
        print(f"Na pausa: {status.state} / {status.transport}")
    finally:
        await session.cancel()

    status = session.status()
    print(f"Após a limpeza: {status.state} / {status.transport}")


if __name__ == "__main__":
    asyncio.run(main())
