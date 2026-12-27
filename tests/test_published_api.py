"""Compatibility checks also runnable against the installed 0.1.0 wheel."""

import asyncio

from llm_pit_stop import Breakpoint, SessionState, TextStream, TransportState


def test_partial_unicode_and_close_contract():
    async def exercise():
        ready = asyncio.Event()
        closes = []

        async def chunks():
            yield "olá "
            yield "🌍"
            ready.set()
            await asyncio.Future()

        async def close():
            closes.append(True)

        class Adapter:
            async def open(self, prompt):
                assert prompt == "prompt"
                return TextStream(chunks(), close)

        session = Breakpoint(Adapter())
        await session.start("prompt")
        async with asyncio.timeout(2):
            await ready.wait()
        await session.pause()
        assert session.status().state is SessionState.PAUSED
        assert session.get_response() == "olá 🌍"
        await session.cancel()
        await session.cancel()
        assert session.status().state is SessionState.CANCELLED
        assert session.status().transport is TransportState.CLOSED
        assert session.get_response() == "olá 🌍"
        assert closes == [True]

    asyncio.run(exercise())
