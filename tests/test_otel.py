import asyncio
import subprocess
import sys
from pathlib import Path

import pytest
from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import ALWAYS_ON

from llm_pit_stop import (
    Assessment,
    AsyncIterableAdapter,
    Benchmark,
    Breakpoint,
    Guard,
    Recording,
)
from llm_pit_stop.otel import Telemetry

SECRET = "PRIVATE_VALUE_712"


@pytest.fixture
def probe():
    reader = InMemoryMetricReader()
    meter = MeterProvider(metric_readers=[reader])
    exporter = InMemorySpanExporter()
    provider = TracerProvider(sampler=ALWAYS_ON)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    before = trace.get_tracer_provider(), metrics.get_meter_provider()
    tel = Telemetry(tracer_provider=provider, meter_provider=meter)

    def points(name):
        return [
            p
            for r in reader.get_metrics_data().resource_metrics
            for s in r.scope_metrics
            for m in s.metrics
            if m.name == "llm_pit_stop." + name
            for p in m.data.data_points
        ]

    yield tel, exporter.get_finished_spans, points, provider.get_tracer("application")
    assert before == (trace.get_tracer_provider(), metrics.get_meter_provider())
    assert SECRET not in str(reader.get_metrics_data())
    assert all(SECRET not in s.to_json() for s in exporter.get_finished_spans())
    provider.shutdown()
    meter.shutdown()


def test_no_dependencies():
    subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            "from llm_pit_stop import Guard,Recording;import sys;"
            "assert list(Guard.text(stop_at='!').wrap(Recording.capture(['hi!']).replay()))==['hi'];"
            "assert 'opentelemetry' not in sys.modules",
        ],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )


def test_pause_resume_and_current_context(probe):
    tel, spans, points, tracer = probe
    events = []
    with tracer.start_as_current_span("request") as parent:
        guard = Guard.text(
            stop_at=SECRET,
            action="PAUSE",
            telemetry=tel,
            on_event=lambda ev: events.append(ev.kind),
        )
        with guard.wrap(["ok", SECRET, "last"]) as session:
            assert "".join(session) == "ok"
            assert trace.get_current_span() is parent
            assert points("sessions.active")[0].value == 1
            session.resume()
            assert "".join(session) == "last"
    assert events == ["PAUSED", "RESUMED", "COMPLETED"]
    span, root = spans()
    assert span.parent.span_id == root.context.span_id
    assert [e.name for e in span.events] == events[:-1]
    assert points("sessions.active")[0].value == 0
    assert points("session.duration")[0].count == 1
    assert points("chunks")[0].value == 3
    assert points("pauses")[0].value == 1


def test_marker_is_not_an_error(probe):
    tel, spans, points, _ = probe
    session = Guard.text(stop_at="!", telemetry=tel).wrap(
        ["a"] * 100 + ["!"], cancel_remote=lambda: True
    )
    assert len(list(session)) == 100
    session.cancel()
    (span,) = spans()
    assert span.status.status_code == trace.StatusCode.UNSET
    assert span.attributes["remote_cancel"] == "CONFIRMED"
    assert points("interruptions")[0].value == 1
    assert points("remote_cancellations")[0].attributes["status"] == "CONFIRMED"


async def source(value):
    await asyncio.sleep(0)
    yield value


def test_isolated_concurrent_semantic_sessions(probe):
    tel, spans, points, tracer = probe

    class Engine:
        model = SECRET

        async def evaluate(self, checkpoint):
            await asyncio.sleep(0)
            return Assessment(0.99, SECRET, 8, 1)

    guard = Guard.semantic(
        engine=Engine(), question=SECRET, context=SECRET, telemetry=tel
    )

    async def run(i):
        with tracer.start_as_current_span("request") as parent:
            async with guard.wrap(source(SECRET + "\n")) as s:
                assert [x async for x in s] == [SECRET + "\n"]
                assert trace.get_current_span() is parent

    async def main():
        await asyncio.gather(*(run(i) for i in range(8)))

    asyncio.run(main())
    assert len(spans()) == 24
    for root in (s for s in spans() if s.name == "request"):
        (session,) = [
            s for s in spans() if s.parent and s.parent.span_id == root.context.span_id
        ]
        (child,) = [
            s
            for s in spans()
            if s.parent and s.parent.span_id == session.context.span_id
        ]
        assert child.name == "llm_pit_stop.semantic.evaluate"
        assert child.attributes["applied"] == "CONTINUE"
    assert points("evaluator.duration")[0].count == 8
    assert points("evaluator.violations")[0].value == 8
    assert sum(p.value for p in points("evaluator.tokens")) == 72
    assert points("sessions.active")[0].value == 0


def test_evaluator_failure(probe):
    tel, spans, points, _ = probe

    class Engine:
        model = SECRET

        async def evaluate(self, checkpoint):
            raise RuntimeError(SECRET)

    async def run():
        guard = Guard.semantic(engine=Engine(), question=SECRET, telemetry=tel)
        async with guard.wrap(source("ok\n")) as session:
            assert [x async for x in session] == ["ok\n"]

    asyncio.run(run())
    assert points("evaluator.errors")[0].value == 1
    assert spans()[0].status.status_code == trace.StatusCode.ERROR
    assert not points("evaluator.tokens")


@pytest.mark.parametrize("record", [True, False])
def test_manual_sessions(probe, record):
    tel, spans, points, _ = probe

    async def run():
        session = Breakpoint(AsyncIterableAdapter(source), record=record, telemetry=tel)
        await session.start(SECRET)
        await session.wait()
        await session.cancel()

    asyncio.run(run())
    assert len(spans()) == 1
    assert bool(points("recordings")) == record
    assert points("sessions.active")[0].value == 0


def test_capture_replay(probe):
    tel, spans, points, _ = probe
    r = Recording.capture(["é", SECRET], telemetry=tel)
    it = r.replay(telemetry=tel)
    assert next(it) == "é"
    it.close()

    async def run():
        rec = await Recording.acapture(source(SECRET), telemetry=tel)
        assert [x async for x in rec.areplay(telemetry=tel)] == [SECRET]

    asyncio.run(run())
    assert points("recording.size")[0].sum == 2 + 2 * len(SECRET)
    assert {p.attributes["state"] for p in points("replays")} == {
        "CANCELLED",
        "COMPLETED",
    }
    assert len(spans()) == 4


def test_benchmark_and_compare(probe, tmp_path):
    tel, spans, points, _ = probe
    report = tmp_path / SECRET
    data = Path(__file__).resolve().parents[1] / "examples" / "dataset.json"
    result = Benchmark.run(data, lambda text: True, telemetry=tel, out=report)
    assert points("benchmark.cases")[0].value == result["n"]
    Benchmark.compare(
        report, report, before_engine="python", after_engine="python", telemetry=tel
    )
    assert len(spans()) == 2


def test_exception_not_exported(probe):
    tel, spans, points, _ = probe

    def broken():
        raise ValueError(SECRET)
        yield

    with pytest.raises(ValueError, match=SECRET):
        Recording.capture(broken(), telemetry=tel)
    assert spans()[0].status.status_code == trace.StatusCode.ERROR
    assert points("errors")[0].value == 1


def test_broken_instruments_do_not_affect_delivery(probe, monkeypatch):
    tel, spans, points, _ = probe

    def broken(*args, **kwargs):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(tel._tracer, "start_span", broken)
    monkeypatch.setattr(tel._metrics["sessions"], "add", broken)
    assert list(Guard.jsonl(telemetry=tel).wrap(['{"a":1}\n'])) == [{"a": 1}]


def test_external_cancel_closes_session(probe):
    tel, spans, points, _ = probe

    async def run():
        entered = asyncio.Event()

        async def blocked():
            entered.set()
            await asyncio.Event().wait()
            yield SECRET

        session = Guard.text(stop_at=SECRET, telemetry=tel).wrap(blocked())
        task = asyncio.create_task(anext(session))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert len(spans()) == 1
    assert points("sessions.active")[0].value == 0
    assert spans()[0].attributes["reason"] == "EXTERNAL_CANCEL"


def test_provider_tokens_and_private_marker(probe):
    tel, spans, _, _ = probe
    session = Guard.text(stop_at=["!", SECRET], telemetry=tel).wrap(
        [SECRET], provider_output_tokens=lambda: 42
    )
    assert not list(session)
    attrs = spans()[0].attributes
    assert attrs["provider.output_tokens"] == 42
    assert attrs["marker_index"] == 1


def test_metrics_only_never_acquires_a_tracer(probe, monkeypatch):
    _, spans, points, tracer = probe
    reader = InMemoryMetricReader()
    provider = MeterProvider(metric_readers=[reader])

    def forbid(*args, **kwargs):
        pytest.fail("metrics-only must not call tracing APIs")

    monkeypatch.setattr(trace, "get_tracer", forbid)
    monkeypatch.setattr(Telemetry, "_start", forbid)
    observer = Telemetry(meter_provider=provider, traces=False)

    class Engine:
        model = SECRET

        async def evaluate(self, checkpoint):
            return Assessment(0.99, SECRET, 2, 1)

    async def exercise():
        guard = Guard.semantic(engine=Engine(), question=SECRET, telemetry=observer)
        async with guard.wrap(source(SECRET + "\n")) as session:
            assert [s async for s in session] == [SECRET + "\n"]

    try:
        with tracer.start_as_current_span("request") as root:
            rec = Recording.capture(["a!"], telemetry=observer)
            guard = Guard.text(stop_at="!", telemetry=observer)
            with guard.wrap(rec.replay(telemetry=observer)) as session:
                assert list(session) == ["a"]
            asyncio.run(exercise())
            assert trace.get_current_span() is root
        assert [s.name for s in spans()] == ["request"]
        totals = {
            m.name: sum(
                getattr(p, "value", getattr(p, "count", 0)) for p in m.data.data_points
            )
            for r in reader.get_metrics_data().resource_metrics
            for sc in r.scope_metrics
            for m in sc.metrics
        }
        assert totals["llm_pit_stop.sessions"] == 2
        assert totals["llm_pit_stop.sessions.active"] == 0
        assert totals["llm_pit_stop.evaluator.tokens"] == 3
        for name in ("recordings", "replays", "interruptions", "evaluator.calls"):
            assert totals["llm_pit_stop." + name] == 1
    finally:
        provider.shutdown()


@pytest.mark.parametrize("sampled", [False, True])
def test_parent_sampling_controls_children_but_not_metrics(sampled):
    from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased
    from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags

    # Force the opposite root policy to prove an incoming trace wins.
    provider = TracerProvider(
        sampler=ParentBased(TraceIdRatioBased(0 if sampled else 1))
    )
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    reader = InMemoryMetricReader()
    meter = MeterProvider(metric_readers=[reader])
    observer = Telemetry(tracer_provider=provider, meter_provider=meter)
    flags = TraceFlags(TraceFlags.SAMPLED if sampled else TraceFlags.DEFAULT)
    parent = NonRecordingSpan(SpanContext(123, 456, True, flags))

    class Engine:
        model = SECRET

        async def evaluate(self, checkpoint):
            return Assessment(0.99, SECRET)

    async def run():
        guard = Guard.semantic(engine=Engine(), question=SECRET, telemetry=observer)
        with trace.use_span(parent):
            async with guard.wrap(source("hello\n")) as session:
                assert [v async for v in session] == ["hello\n"]

    try:
        asyncio.run(run())
        spans = exporter.get_finished_spans()
        assert len(spans) == (2 if sampled else 0)
        if sampled:
            child, session = spans
            assert session.parent.span_id == 456
            assert child.parent.span_id == session.context.span_id
            assert child.context.trace_id == 123
            assert session.attributes["coverage_complete"] is True
            assert session.attributes["usage_complete"] is False
        metrics_by_name = {
            m.name: m
            for r in reader.get_metrics_data().resource_metrics
            for sc in r.scope_metrics
            for m in sc.metrics
        }
        for name in ("sessions", "evaluator.calls"):
            assert (
                metrics_by_name["llm_pit_stop." + name].data.data_points[0].value == 1
            )
    finally:
        meter.shutdown()
        provider.shutdown()


def test_invalid_trace_switch():
    with pytest.raises(TypeError):
        Telemetry(traces="false")
