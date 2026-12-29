import asyncio
import sqlite3
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from llm_pit_stop import AgentRun, CheckpointConflict, RecoveryRequired


def run(path, **kw):
    return AgentRun(path, run_id="order-42", workflow_version="1", **kw)


def test_resume_100_steps(tmp_path):
    path = tmp_path / "run.db"
    calls = []
    def execute(i, key):
        calls.append(i)
        if i == 73 and calls.count(i) == 1:
            raise RuntimeError("temporary failure")
        return {"index": i}

    def workflow(r, retry=False):
        return [r.step(str(i), lambda key: execute(i, key), input=i,
                       retry_safe=True, retry_failed=retry) for i in range(100)]

    with pytest.raises(RuntimeError):
        workflow(run(path))
    assert len(calls) == 74
    result = workflow(run(path), retry=True)
    assert result == [{"index": i} for i in range(100)]
    assert calls == list(range(74)) + list(range(73, 100))
    assert len(run(path).history()) == 101
    assert all(s["state"] == "DONE" for s in run(path).status())


def test_stable_key_and_safe_retry(tmp_path):
    path = tmp_path / "run.db"
    keys = []
    def fail(key):
        keys.append(key)
        raise OSError("error")
    r = run(path)
    with pytest.raises(OSError):
        r.tool("payment", fail, input={"amount": 5}, retry_safe=True)
    with pytest.raises(RecoveryRequired):
        r.tool("payment", fail, input={"amount": 5}, retry_safe=True)
    assert run(path).tool("payment", lambda key: keys.append(key) or None,
                          input={"amount": 5}, retry_safe=True, retry_failed=True) is None
    assert keys[0] == keys[1]
    assert r.tool("payment", fail, input={"amount": 5}, retry_safe=True) is None
    assert [a["state"] for a in r.history()] == ["FAILED", "DONE"]


def test_unsafe_retry_and_reconcile(tmp_path):
    r = run(tmp_path / "run.db")
    def fail(key):
        raise RuntimeError("ambiguous")
    with pytest.raises(RuntimeError):
        r.tool("charge", fail)
    with pytest.raises(RecoveryRequired):
        r.tool("charge", fail, retry_failed=True)
    with pytest.raises(CheckpointConflict):
        r.resolve("charge", attempt=2, result={"paid": True})
    r.resolve("charge", attempt=1, result={"paid": True})
    assert r.tool("charge", fail) == {"paid": True}
    assert r.history()[0]["state"] == "RECONCILED"


def test_authorized_retry_and_version(tmp_path):
    path = tmp_path / "run.db"
    r = run(path)
    def fail(key):
        raise ValueError()
    with pytest.raises(ValueError):
        r.step("a", fail, input={"x": 1})
    with pytest.raises(ValueError):
        r.resolve("a", attempt=1)
    with pytest.raises(ValueError):
        r.resolve("a", attempt=1, result=None, retry=True)
    r.resolve("a", attempt=1, retry=True)
    assert r.step("a", lambda key: 42, input={"x": 1}) == 42
    with pytest.raises(CheckpointConflict):
        r.resolve("a", attempt=1, retry=True)
    with pytest.raises(CheckpointConflict):
        r.step("a", fail, input={"x": 2})
    with pytest.raises(CheckpointConflict):
        r.tool("a", fail, input={"x": 1})
    with pytest.raises(CheckpointConflict):
        r.step("a", fail, input={"x": 1}, retry_safe=True)
    with pytest.raises(CheckpointConflict):
        AgentRun(path, run_id="order-42", workflow_version="2")
    assert AgentRun(path, run_id="other", workflow_version="2").status() == []


def test_json_contract_and_no_input_storage(tmp_path):
    path = tmp_path / "run.db"
    r = run(path)
    for value in ((1,), {1: "bad"}, float("nan"), "a" * (1024 * 1024)):
        with pytest.raises((ValueError, TypeError)):
            r.step("bad-input", lambda key: 1, input=value)
    assert r.status() == []
    with pytest.raises(TypeError):
        r.step("bad-output", lambda key: object())
    assert r.status()[0]["state"] == "UNCERTAIN"
    assert r.step("ok", lambda key: {"b": [1, True], "a": "ok"},
                  input={"secret": "never_saved_input"}) == {"a": "ok", "b": [1, True]}
    with sqlite3.connect(path) as db:
        assert "never_saved_input" not in "\n".join(db.iterdump())


def test_parallel_worker_does_not_reexecute(tmp_path):
    path = tmp_path / "run.db"
    entered, release = threading.Event(), threading.Event()
    def callback(key):
        entered.set()
        assert release.wait(5)
        return "done"
    with ThreadPoolExecutor(max_workers=2) as pool:
        future = pool.submit(run(path).tool, "charge", callback)
        try:
            assert entered.wait(5)
            with pytest.raises(RecoveryRequired):
                run(path).tool("charge", lambda key: pytest.fail("duplicate"))
        finally:
            release.set()
        assert future.result(timeout=5) == "done"
    assert run(path).tool("charge", lambda key: pytest.fail("duplicate")) == "done"


def test_abrupt_process_exit(tmp_path):
    path = tmp_path / "run.db"
    code = """import os, sys
from llm_pit_stop import AgentRun
r = AgentRun(sys.argv[1], run_id='order-42', workflow_version='1')
r.step('prepare', lambda _: {'ready': True})
r.tool('charge', lambda _: os._exit(17))
"""
    child = subprocess.run([sys.executable, "-c", code, str(path)], timeout=20)
    assert child.returncode == 17
    r = run(path)
    assert r.step("prepare", lambda key: pytest.fail("duplicate")) == {"ready": True}
    assert r.status()[1]["state"] == "RUNNING"
    with pytest.raises(RecoveryRequired):
        r.tool("charge", lambda key: pytest.fail("duplicate"))
    r.resolve("charge", attempt=1, result={"receipt": "verified"})
    assert r.tool("charge", lambda key: pytest.fail("duplicate")) == {"receipt": "verified"}


def test_async_cancel_and_recovery(tmp_path):
    async def workflow():
        path = tmp_path / "run.db"
        r = run(path)
        ready = asyncio.Event()
        async def callback(key):
            ready.set()
            await asyncio.Event().wait()
        task = asyncio.create_task(r.atool("fetch", callback, retry_safe=True))
        await ready.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        r = run(path)
        assert r.status()[0]["state"] == "UNCERTAIN"
        with pytest.raises(RecoveryRequired):
            await r.atool("fetch", callback, retry_safe=True, retry_failed=True)
        r.resolve("fetch", attempt=1, retry=True)
        async def complete(key):
            return [1, 2]
        assert await r.atool("fetch", complete, retry_safe=True) == [1, 2]
        assert await r.atool("fetch", callback, retry_safe=True) == [1, 2]
        assert await r.astep("next", complete) == [1, 2]
    asyncio.run(workflow())


def test_telemetry_no_payloads(tmp_path):
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.sampling import ALWAYS_ON
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from llm_pit_stop.otel import Telemetry

    exporter = InMemorySpanExporter()
    tracer = TracerProvider(sampler=ALWAYS_ON)
    tracer.add_span_processor(SimpleSpanProcessor(exporter))
    reader = InMemoryMetricReader()
    meter = MeterProvider(metric_readers=[reader])
    try:
        r = run(tmp_path / "run.db", telemetry=Telemetry(
            tracer_provider=tracer, meter_provider=meter))
        for _ in range(2):
            r.tool("private-step", lambda key: "private-result", input="private-input")
        spans = exporter.get_finished_spans()
        assert [s.attributes["state"] for s in spans] == ["COMPLETED", "REUSED"]
        assert all(s.name == "llm_pit_stop.agent.step" for s in spans)
        assert all("private" not in str(s.attributes) for s in spans)
        metrics = {m.name: m for rm in reader.get_metrics_data().resource_metrics
                   for sm in rm.scope_metrics for m in sm.metrics}
        assert sum(p.value for p in metrics["llm_pit_stop.agent.steps"].data.data_points) == 2
        assert metrics["llm_pit_stop.agent.cache_hits"].data.data_points[0].value == 1
        assert "private" not in str(metrics)
    finally:
        tracer.shutdown()
        meter.shutdown()
