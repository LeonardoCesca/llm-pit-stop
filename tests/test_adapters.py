import asyncio
import os
import sys
from importlib.metadata import version
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from llm_pit_stop import (
    AsyncIterableAdapter,
    Breakpoint,
    EventStreamAdapter,
    FailureReason,
    LiteLLMAdapter,
    SessionState,
    TextStream,
    TransportState,
)


async def settled(session):
    async with asyncio.timeout(5):
        while session.status().worker_pending or session.status().close_pending:
            await asyncio.sleep(0)
    return session.status()


def fake_sdk(monkeypatch, acompletion):
    module = ModuleType("litellm")
    module.acompletion = acompletion
    monkeypatch.setitem(sys.modules, "litellm", module)


def event(*choices):
    return SimpleNamespace(choices=list(choices))


def choice(content=None, index=0, finish_reason=None, **other_fields):
    return SimpleNamespace(
        index=index,
        delta=SimpleNamespace(content=content, **other_fields),
        finish_reason=finish_reason,
    )


def test_generic_async_factory_closes_the_iterator_when_source_cannot_close():
    async def run():
        opened = []
        closed = []

        async def generate():
            try:
                yield "text"
            finally:
                closed.append(True)

        class Iterable:
            def __aiter__(self):
                return generate()

        async def factory(prompt):
            opened.append(prompt)
            return Iterable()

        stream = await AsyncIterableAdapter(factory).open("prompt")
        assert await anext(stream.chunks) == "text"
        await stream.close()
        assert opened == ["prompt"]
        assert closed == [True]

    asyncio.run(run())


def test_generic_source_close_has_priority():
    async def run():
        calls = []

        class Source:
            async def __aiter__(self):
                yield "text"

            async def aclose(self):
                calls.append("closed")

        session = Breakpoint(AsyncIterableAdapter(lambda prompt: Source()))
        await session.start("prompt")
        assert (await settled(session)).transport is TransportState.CLOSED
        await session.cancel()
        assert calls == ["closed"]
        assert session.get_response() == "text"

    asyncio.run(run())


def test_generic_stream_without_close_reports_unknown():
    async def run():
        class Iterator:
            def __aiter__(self):
                return self

            async def __anext__(self):
                raise StopAsyncIteration

        session = Breakpoint(AsyncIterableAdapter(lambda prompt: Iterator()))
        await session.start("prompt")
        status = await settled(session)
        assert status.state is SessionState.COMPLETED
        assert status.transport is TransportState.UNKNOWN

    asyncio.run(run())


@pytest.mark.parametrize(
    ("make_event", "extract_text"),
    [
        (lambda text: {"delta": text}, lambda event: event.get("delta")),
        (lambda text: SimpleNamespace(piece=text), lambda event: event.piece),
    ],
)
def test_event_stream_adapter_pauses_and_closes_caller_configured_providers(
    make_event, extract_text
):
    async def run():
        reading_tail = asyncio.Event()
        prompts = []
        cleanup = []

        async def factory(prompt):
            prompts.append(prompt)

            async def events():
                try:
                    yield make_event(None)
                    yield make_event(" prefix\n")
                    yield make_event(" prefix\n")
                    reading_tail.set()
                    await asyncio.Future()
                finally:
                    cleanup.append("closed")

            return events()

        session = Breakpoint(EventStreamAdapter(factory, text_from_event=extract_text))
        try:
            await session.start("request")
            await asyncio.wait_for(reading_tail.wait(), timeout=5)
            await session.pause()
            assert session.status().state is SessionState.PAUSED
            assert session.get_response() == " prefix\n prefix\n"
        finally:
            await session.cancel()

        assert session.status().transport is TransportState.CLOSED
        assert prompts == ["request"]
        assert cleanup == ["closed"]

    asyncio.run(run())


@pytest.mark.parametrize(
    "connection",
    [
        {},
        {"api_base": "https://provider.example/v1", "api_key": "fixture-credential"},
    ],
)
def test_litellm_extracts_only_first_choice_visible_text(monkeypatch, connection):
    async def run():
        requests = []
        closed = []

        class Stream:
            async def __aiter__(self):
                yield event(choice(role="assistant", reasoning_content="hidden"))
                yield event()
                yield event(choice("ignored", index=1), choice("caf\u00e9 "))
                yield event(choice(tool_calls=[{"name": "private tool"}]))
                yield event(choice("caf\u00e9 "))
                yield event(choice("\n"))

            async def aclose(self):
                closed.append(True)

        async def acompletion(**kwargs):
            requests.append(kwargs)
            return Stream()

        fake_sdk(monkeypatch, acompletion)
        session = Breakpoint(
            LiteLLMAdapter("openai/example", max_completion_tokens=128, **connection)
        )
        await session.start("prompt")
        status = await settled(session)
        assert status.state is SessionState.COMPLETED
        assert status.transport is TransportState.CLOSED
        assert session.get_response() == "caf\u00e9 caf\u00e9 \n"
        assert closed == [True]
        assert requests == [
            {
                "model": "openai/example",
                "messages": [{"role": "user", "content": "prompt"}],
                "stream": True,
                "n": 1,
                "num_retries": 0,
                "max_retries": 0,
                "fallbacks": [],
                "max_completion_tokens": 128,
                "no-log": True,
                **connection,
            }
        ]

    asyncio.run(run())


def test_litellm_reports_token_limit_when_stream_contains_only_reasoning(monkeypatch):
    async def run():
        requests = []
        reasons = []

        async def acompletion(**kwargs):
            requests.append(kwargs)

            async def events():
                yield event(choice(reasoning_content="internal text"))
                yield event(choice(index=1, finish_reason="stop"), choice(finish_reason="length"))

            return events()

        fake_sdk(monkeypatch, acompletion)
        session = Breakpoint(
            LiteLLMAdapter(
                "groq/openai/gpt-oss-20b",
                max_completion_tokens=1024,
                reasoning_effort="low",
                on_finish_reason=reasons.append,
            )
        )
        await session.start("prompt")
        status = await settled(session)
        assert status.state is SessionState.COMPLETED
        assert status.transport is TransportState.CLOSED
        assert session.get_response() == ""
        assert reasons == ["length"]
        assert len(requests) == 1
        assert requests[0]["reasoning_effort"] == "low"
        assert requests[0]["max_completion_tokens"] == 1024

    asyncio.run(run())


@pytest.mark.parametrize(
    ("bad_event", "reason"),
    [
        (event(choice(123)), FailureReason.INVALID_FRAGMENT),
        (object(), FailureReason.PROVIDER_ERROR),
    ],
)
def test_litellm_malformed_events_preserve_prefix(monkeypatch, bad_event, reason):
    async def run():
        closed = []

        async def chunks():
            try:
                yield event(choice("prefix"))
                yield bad_event
            finally:
                closed.append(True)

        async def acompletion(**kwargs):
            return chunks()

        fake_sdk(monkeypatch, acompletion)
        session = Breakpoint(LiteLLMAdapter("openai/example"))
        await session.start("prompt")
        status = await settled(session)
        assert status.state is SessionState.FAILED
        assert status.failure is reason
        assert status.transport is TransportState.CLOSED
        assert session.get_response() == "prefix"
        assert closed == [True]

    asyncio.run(run())


def test_litellm_pause_cancels_read_before_close(monkeypatch):
    async def run():
        reading = asyncio.Event()
        operations = []

        class Stream:
            async def __aiter__(self):
                yield event(choice("prefix"))
                reading.set()
                try:
                    await asyncio.Future()
                finally:
                    operations.append("read stopped")

            async def aclose(self):
                operations.append("closed")
                raise OSError("close failed")

        async def acompletion(**kwargs):
            return Stream()

        fake_sdk(monkeypatch, acompletion)
        session = Breakpoint(LiteLLMAdapter("openai/example"))
        try:
            await session.start("prompt")
            await asyncio.wait_for(reading.wait(), timeout=5)
            await session.pause()
            assert session.get_response() == "prefix"
            assert session.status().state is SessionState.PAUSED
        finally:
            await session.cancel()
        assert session.status().transport is TransportState.CLOSE_FAILED
        assert operations == ["read stopped", "closed"]

    asyncio.run(run())


def test_litellm_stream_without_close_reports_unknown(monkeypatch):
    async def run():
        class Stream:
            async def __aiter__(self):
                yield event(choice("text"))

        async def acompletion(**kwargs):
            return Stream()

        fake_sdk(monkeypatch, acompletion)
        session = Breakpoint(LiteLLMAdapter("openai/example"))
        await session.start("prompt")
        status = await settled(session)
        assert status.state is SessionState.COMPLETED
        assert status.transport is TransportState.UNKNOWN
        assert session.get_response() == "text"

    asyncio.run(run())


def test_missing_litellm_is_reported_when_opening(monkeypatch):
    monkeypatch.setitem(sys.modules, "litellm", None)
    adapter = LiteLLMAdapter("openai/example")
    with pytest.raises(RuntimeError, match=r"llm-pit-stop\[litellm\]"):
        asyncio.run(adapter.open("prompt"))


def test_litellm_import_does_not_hide_broken_transitive_dependency(tmp_path, monkeypatch):
    (tmp_path / "litellm.py").write_text("import missing_test_dependency\n", encoding="utf-8")
    monkeypatch.delitem(sys.modules, "litellm", raising=False)
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(ModuleNotFoundError, match="missing_test_dependency"):
        asyncio.run(LiteLLMAdapter("openai/example").open("prompt"))


@pytest.mark.live
def test_live_chat_completion_via_litellm():
    budget = os.environ.get("LLM_PIT_STOP_LIVE_CALL_BUDGET")
    if budget is None:
        pytest.skip("BLOCKED: explicit one-call budget is absent")
    if budget != "1":
        pytest.fail("LLM_PIT_STOP_LIVE_CALL_BUDGET must be 1")

    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
    model = os.environ.get("LLM_PIT_STOP_LIVE_MODEL")
    if not model:
        pytest.skip("BLOCKED: LLM_PIT_STOP_LIVE_MODEL is absent")
    provider, separator, _ = model.partition("/")
    provider = provider if separator else "auto"
    default_credentials = {"openai": "OPENAI_API_KEY", "groq": "GROQ_API_KEY"}
    credential = os.environ.get("LLM_PIT_STOP_LIVE_KEY_ENV") or default_credentials.get(provider)
    if credential and not os.environ.get(credential):
        pytest.skip(f"BLOCKED: {credential} is absent")
    pytest.importorskip("litellm", reason="BLOCKED: optional LiteLLM SDK is absent")
    print(
        f"provider={provider} model={model} sdk=LiteLLM/{version('litellm')} "
        "endpoint=Chat Completions budget=1 max_completion_tokens=128"
    )

    async def run():
        adapter = LiteLLMAdapter(model, max_completion_tokens=128)
        expected_prefix = []

        class FirstText:
            async def open(self, prompt):
                stream = await adapter.open(prompt)

                async def chunks():
                    async for fragment in stream.chunks:
                        if fragment:
                            expected_prefix.append(fragment)
                            yield fragment
                            # Let the test pause after capture, before the next read.
                            await asyncio.Future()

                return TextStream(chunks(), stream.close)

        session = Breakpoint(FirstText(), cancel_timeout=5)
        try:
            await session.start("Reply with exactly one word: READY.")
            async with asyncio.timeout(30):
                while not session.get_response() and session.status().worker_pending:
                    await asyncio.sleep(0.01)
            assert session.get_response(), session.status()
            await session.pause()
            assert session.status().state is SessionState.PAUSED
            assert session.get_response() == "".join(expected_prefix)
        finally:
            await session.cancel()
            print(f"local transport={session.status().transport}")
        assert session.status().transport is TransportState.CLOSED

    asyncio.run(run())
