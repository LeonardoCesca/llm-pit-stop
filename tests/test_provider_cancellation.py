"""Offline provider contracts. Never contact inference endpoints."""
import asyncio
from types import SimpleNamespace as Obj

import pytest

from llm_pit_stop import Guard, Assessment
from llm_pit_stop.cancellation import openai_background, vllm_abort


class Client:
    def __init__(self, cancel):
        self.responses = Obj(cancel=cancel)

    def with_options(self, *, max_retries):
        assert max_retries == 0
        return self


def response(identifier="resp_123", status="in_progress"):
    return Obj(background=True, id=identifier, status=status)


@pytest.mark.parametrize("status,expected", [
    ("cancelled", "CONFIRMED"), ("queued", "REQUESTED"),
    ("in_progress", "REQUESTED"), ("completed", "FAILED"),
    ("failed", "FAILED"), (None, "FAILED"), ("unknown", "FAILED"),
])
def test_sync_openai_contract(status, expected):
    calls = []
    def cancel(identifier):
        calls.append(identifier)
        return response(identifier, status)

    hook = openai_background(Client(cancel), response())
    with Guard.text(stop_at="STOP").wrap(["olá ", "ST", "OP", "hidden"],
                                          cancel_remote=hook) as session:
        assert "".join(session) == "olá "
        session.cancel()
    assert calls == ["resp_123"]
    assert session.report.remote_cancel == expected


@pytest.mark.parametrize("identifier", ["", None, "resp_", "x", "resp_a/b", "resp_../x", "resp_1?x"])
def test_invalid_id(identifier):
    with pytest.raises(ValueError):
        openai_background(Client(None), response(identifier))


def test_foreground_rejected():
    with pytest.raises(ValueError):
        openai_background(Client(None), Obj(id="resp_123", background=False))


def test_no_call_on_completion_or_pause():
    calls = []
    hook = openai_background(Client(calls.append), response())
    with Guard.text(stop_at="!", action="PAUSE").wrap(["ok!", "next"], cancel_remote=hook) as s:
        assert "".join(s) == "ok"
        assert calls == []
        s.resume()
        assert "".join(s) == "next"
    assert calls == []


@pytest.mark.parametrize("failure", ["id", "timeout", "transport", "cancelled"])
def test_remote_failure_always_closes_local(failure):
    async def scenario():
        calls = []
        async def cancel(identifier):
            calls.append(identifier)
            if failure == "timeout":
                await asyncio.Event().wait()
            if failure == "transport":
                raise ConnectionError("private message")
            if failure == "cancelled":
                raise asyncio.CancelledError
            return response("resp_wrong", "cancelled")

        async def source():
            try:
                yield "approved!"
                yield "hidden"
            finally:
                calls.append("closed")

        hook = openai_background(Client(cancel), response())
        async with Guard.text(stop_at="!").awrap(
            source(), cancel_remote=hook, cleanup_timeout=0.02
        ) as s:
            assert "".join([x async for x in s]) == "approved"
            await s.cancel()
        assert calls == ["resp_123", "closed"]
        assert s.report.remote_cancel == "FAILED"
        assert s.report.local_close == "CLOSED"
        assert s.report.reason == "STOP_MARKER"
    asyncio.run(asyncio.wait_for(scenario(), 3))


def test_vllm_concurrent_request_isolation():
    async def scenario():
        calls = []
        async def abort(identifier):
            await asyncio.sleep(0)
            calls.append(identifier)
            return True  # Even a truthy engine return is not terminal evidence.
        async def source():
            yield "prefix!"
        async def one(i):
            hook = vllm_abort(Obj(abort=abort), str(i))
            async with Guard.text(stop_at="!").awrap(source(), cancel_remote=hook) as s:
                assert "".join([x async for x in s]) == "prefix"
            assert s.report.remote_cancel == "REQUESTED"
        await asyncio.gather(*(one(i) for i in range(100)))
        assert sorted(map(int, calls)) == list(range(100))
    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["shadow", "enforce"])
def test_semantic_policy(mode):
    async def scenario():
        calls = []
        async def cancel(identifier):
            calls.append(identifier)
            return response(identifier, "cancelled")

        async def evaluate(checkpoint):
            return Assessment(0.99, "offline")

        async def source():
            yield "held\n"

        guard = Guard.semantic(engine=Obj(model="offline", evaluate=evaluate),
                               question="Violation?", mode=mode, action="CANCEL")
        async with guard.awrap(source(), cancel_remote=openai_background(
            Client(cancel), response()
        )) as s:
            assert [x async for x in s] == ([] if mode == "enforce" else ["held\n"])
        assert calls == (["resp_123"] if mode == "enforce" else [])
        if calls:
            assert s.report.remote_cancel == "CONFIRMED"
    asyncio.run(scenario())


def test_telemetry_only_records_duration_and_bounded_outcome():
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader
    from llm_pit_stop.otel import Telemetry

    reader = InMemoryMetricReader()
    meter = MeterProvider(metric_readers=[reader])
    try:
        hook = openai_background(Client(lambda i: response(i, "cancelled")), response())
        guard = Guard.text(stop_at="!", telemetry=Telemetry(meter_provider=meter, traces=False))
        for source in (["ok!"], ["ok"]):
            list(guard.wrap(source, cancel_remote=hook))
        metrics = [m for rm in reader.get_metrics_data().resource_metrics
                   for sm in rm.scope_metrics for m in sm.metrics]
        duration, = [m for m in metrics if m.name == "llm_pit_stop.remote_cancel.duration"]
        point, = duration.data.data_points
        assert point.count == 1 and point.sum >= 0
        assert point.attributes["status"] == "CONFIRMED"
        assert "resp_123" not in str(metrics)
    finally:
        meter.shutdown()


@pytest.mark.parametrize("code", [200, 429, 500])
def test_real_async_openai_sdk_mock_transport(code):
    openai = pytest.importorskip("openai")
    import httpx

    async def scenario():
        requests = []
        async def handler(request):
            requests.append((request.method, request.url.path))
            return httpx.Response(code, json={"id": "resp_123", "status": "cancelled",
                                             "object": "response", "background": True})

        async def source():
            yield "safe!"

        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport, trust_env=False) as http:
            client = openai.AsyncOpenAI(api_key="offline", base_url="https://mock.invalid/v1",
                                        http_client=http)
            hook = openai_background(client, response())
            async with Guard.text(stop_at="!").awrap(source(), cancel_remote=hook) as s:
                assert [chunk async for chunk in s] == ["safe"]
            assert s.report.remote_cancel == ("CONFIRMED" if code == 200 else "FAILED")
            assert requests == [("POST", "/v1/responses/resp_123/cancel")]
            assert not http.is_closed
    asyncio.run(scenario())


def test_mismatched_clients_fail_closed_without_remote_io():
    calls = []
    async def async_cancel(identifier):
        calls.append(identifier)
    hook = openai_background(Client(async_cancel), response())
    with Guard.text(stop_at="!").wrap(["ok!"], cancel_remote=hook) as s:
        assert "".join(s) == "ok"
    assert s.report.remote_cancel == "FAILED"

    async def scenario():
        async def stream():
            yield "ok!"
        sync_hook = openai_background(Client(calls.append), response())
        async with Guard.text(stop_at="!").awrap(stream(), cancel_remote=sync_hook) as s:
            assert [x async for x in s] == ["ok"]
        assert s.report.remote_cancel == "FAILED"
    asyncio.run(scenario())
    assert calls == []


def test_task_cancel_during_remote_call_drains_cleanup_once():
    async def scenario():
        started, release = asyncio.Event(), asyncio.Event()
        calls = []
        async def cancel(identifier):
            calls.append(identifier)
            started.set()
            await release.wait()
            return response(identifier, "cancelled")
        async def stream():
            try:
                yield "!"
            finally:
                calls.append("close")
        hook = openai_background(Client(cancel), response())
        s = Guard.text(stop_at="!").awrap(stream(), cancel_remote=hook)
        pending = asyncio.create_task(anext(s))
        await started.wait()
        pending.cancel()
        await asyncio.sleep(0)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await pending
        await s.cancel()
        assert calls == ["resp_123", "close"]
        assert s.report.remote_cancel == "CONFIRMED"
        assert s.report.local_close == "CLOSED"
    asyncio.run(asyncio.wait_for(scenario(), 3))


def test_documented_openai_background_stream_end_to_end():
    """Run the guide against real SDK event parsing, using only in-memory HTTP."""
    import json
    from pathlib import Path

    openai = pytest.importorskip("openai")
    import httpx

    guide = Path(__file__).resolve().parents[1] / "PROVIDER_CANCELLATION.md"
    snippet = guide.read_text(encoding="utf-8").split("```python\n")[1].split("\n```")[0]
    namespace = {}
    exec(compile(snippet, str(guide), "exec"), namespace)
    calls = []

    async def handler(request):
        calls.append(request.url.path)
        if request.url.path == "/v1/responses":
            body = json.loads(request.content)
            assert body["background"] is True and body["stream"] is True
            events = [
                {"type": "response.created", "response": {
                    "id": "resp_123", "background": True, "status": "in_progress",
                    "object": "response"}},
                *({"type": "response.output_text.delta", "delta": part}
                  for part in ["approved ", "[EN", "D] hidden", "unread"]),
            ]
            data = "".join("data: " + json.dumps(event) + "\n\n" for event in events)
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=data)
        return httpx.Response(200, json={"id": "resp_123", "status": "cancelled",
                                         "object": "response", "background": True})

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler), trust_env=False) as http:
            client = openai.AsyncOpenAI(api_key="offline", base_url="https://mock.invalid/v1",
                                        http_client=http, max_retries=0)
            output, report = await namespace["generate"](client, "mock", "test")
            assert output == "approved "
            assert report.remote_cancel == "CONFIRMED"
            assert calls == ["/v1/responses", "/v1/responses/resp_123/cancel"]
    asyncio.run(scenario())
