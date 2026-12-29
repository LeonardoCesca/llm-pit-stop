"""Opt-in OpenTelemetry API integration. Never install providers or export content."""

import asyncio
from contextlib import nullcontext
from functools import wraps
from time import perf_counter

_PREFIX = "llm_pit_stop."
_ERRORS = (Exception, asyncio.CancelledError)
_REASONS = frozenset(
    """
STOP_MARKER USER_CANCEL EXTERNAL_CANCEL SEMANTIC_VIOLATION READ_TIMEOUT
TRANSPORT_ERROR CLOSE_ERROR RULE_ERROR DECODER_ERROR COLLECTOR_ERROR
BUFFER_LIMIT INVALID_FRAGMENT PROVIDER_ERROR TIMEOUT AUTH_ERROR RATE_LIMIT
REQUEST_ERROR INVALID_RESPONSE ENGINE_ERROR REDACTION_ERROR BUDGET_EXHAUSTED
""".split()
)


def _safe(fn):
    @wraps(fn)
    def call(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except _ERRORS:
            # A broken observer must not change the stream or expose exception text.
            return None

    return call


class Telemetry:
    """Reusable instruments. Pass application providers or use the existing globals."""

    def __init__(
        self, *, tracer_provider=None, meter_provider=None, traces: bool = True
    ):
        from opentelemetry import metrics, trace

        if type(traces) is not bool:
            raise TypeError("traces must be a boolean")
        self._trace = trace
        self._tracer = (
            trace.get_tracer("llm_pit_stop", tracer_provider=tracer_provider)
            if traces
            else None
        )
        meter = metrics.get_meter("llm_pit_stop", meter_provider=meter_provider)
        self._metrics = {}
        for name in (
            "sessions",
            "interruptions",
            "pauses",
            "errors",
            "chunks",
            "remote_cancellations",
            "evaluator.calls",
            "evaluator.errors",
            "evaluator.tokens",
            "evaluator.violations",
            "evaluator.units",
            "recordings",
            "replays",
            "benchmarks",
            "benchmark.cases",
            "agent.steps",
            "agent.cache_hits",
            "agent.retries",
        ):
            self._metrics[name] = meter.create_counter(_PREFIX + name)
        self._metrics["sessions.active"] = meter.create_up_down_counter(
            _PREFIX + "sessions.active"
        )
        for name in (
            "session.duration",
            "remote_cancel.duration",
            "evaluator.duration",
            "replay.duration",
            "benchmark.duration",
            "recording.size",
            "agent.step.duration",
        ):
            self._metrics[name] = meter.create_histogram(
                _PREFIX + name, unit="By" if name == "recording.size" else "s"
            )

    @_safe
    def _measure(self, name, value, attrs, context):
        instrument = self._metrics[name]
        if name.endswith((".duration", ".size")):
            instrument.record(value, attrs, context=context)
        else:
            instrument.add(value, attrs, context=context)

    @_safe
    def _start(self, name, attrs, **options):
        return self._tracer.start_span(_PREFIX + name, attributes=attrs, **options)


class _Operation:
    """Each operation owns its span. Never leave context attached over a yield."""

    __slots__ = ("telemetry", "name", "attrs", "start", "done", "span", "context")

    def __init__(self, telemetry, name, attrs):
        self.telemetry = telemetry
        self.name = name
        self.attrs = attrs
        self.start = perf_counter()
        self.done = False
        self.span = None
        self.context = None
        if telemetry._tracer is not None:
            span = telemetry._start(name, attrs)
            try:
                if span is not None and span.is_recording():
                    self.span = span
                    self.context = telemetry._trace.set_span_in_context(span)
            except _ERRORS:
                # If tracing fails, keep recording the metrics.
                pass
        if name == "session":
            self.measure("sessions")
            self.measure("sessions.active")

    def measure(self, name, value=1, **labels):
        self.telemetry._measure(
            name, value, self.attrs | labels if labels else self.attrs, self.context
        )

    @_safe
    def event(
        self,
        kind,
        reason,
        chunks,
        remote,
        *,
        action,
        tokens,
        marker_index,
        usage_complete=None,
        coverage_complete=None,
    ):
        reason = reason if type(reason) is str and reason in _REASONS else "OTHER"
        if kind in ("COMPLETED", "CANCELLED", "ERROR"):
            details = None
            if self.span is not None:
                details = {"action": action}
                if tokens is not None:
                    details["provider.output_tokens"] = tokens
                if marker_index is not None:
                    details["marker_index"] = marker_index
                if usage_complete is not None:
                    details.update(
                        usage_complete=usage_complete,
                        coverage_complete=coverage_complete,
                    )
            self.finish(
                kind, chunks=chunks, remote=remote, reason=reason, details=details
            )
        else:
            if kind == "PAUSED":
                self.measure("pauses")
            if self.span is not None:
                self.span.add_event(kind, {"reason": reason})

    @_safe
    def decision(self, event, end):
        self.measure("evaluator.units", status=event.status)
        if event.status == "ASSESSED" and event.reason == "SEMANTIC_VIOLATION":
            self.measure("evaluator.violations")
        if not event.attempted:
            return
        failed = event.status != "ASSESSED"
        self.measure("evaluator.calls")
        self.measure("evaluator.duration", event.duration_ms / 1000)
        if failed:
            self.measure("evaluator.errors")
        for direction, value in (
            ("input", event.input_tokens),
            ("output", event.output_tokens),
        ):
            if value is not None:
                self.measure("evaluator.tokens", value, direction=direction)
        if self.span is None or self.context is None:
            return
        # Use the evaluator's measured interval, excluding callbacks and delivery.
        child = self.telemetry._start(
            "semantic.evaluate",
            {
                "status": event.status,
                "recommended": event.recommended.value,
                "applied": event.applied.value,
            },
            context=self.context,
            start_time=end - int(event.duration_ms * 1_000_000),
        )
        if child is not None:
            try:
                if failed:
                    child.set_status(self.telemetry._trace.StatusCode.ERROR)
            finally:
                child.end(end_time=end)

    @_safe
    def finish(self, state, *, chunks=0, remote=None, reason=None, details=None):
        if self.done:
            return
        self.done = True
        elapsed = perf_counter() - self.start
        failed = state in ("ERROR", "FAILED", "UNCERTAIN")
        if self.name == "session":
            self.measure("sessions.active", -1)
            self.measure("session.duration", elapsed, state=state)
            self.measure("chunks", chunks)
            if state == "CANCELLED":
                self.measure("interruptions", reason=reason or "OTHER")
            if state == "PAUSED":
                self.measure("pauses")
            if remote is not None and state in ("CANCELLED", "ERROR"):
                self.measure("remote_cancellations", status=remote)
        elif self.name == "record":
            self.measure("recordings", state=state)
        elif self.name == "replay":
            self.measure("replays", state=state)
            self.measure("replay.duration", elapsed, state=state)
        elif self.name == "agent.step":
            self.measure("agent.steps", state=state)
            self.measure("agent.step.duration", elapsed, state=state)
        elif self.name.startswith("benchmark"):
            self.measure("benchmarks", state=state)
            self.measure("benchmark.duration", elapsed, state=state)
        if failed:
            self.measure("errors", operation=self.name)
        if self.span is not None:
            try:
                attributes = details if details is not None else {}
                attributes["state"] = state
                if self.name == "session":
                    attributes["chunks_read"] = chunks
                if remote is not None:
                    attributes["remote_cancel"] = remote
                if reason:
                    attributes["reason"] = reason
                self.span.set_attributes(attributes)
                if failed:
                    self.span.set_status(self.telemetry._trace.StatusCode.ERROR)
            finally:
                self.span.end()

    def __enter__(self):
        return self

    def __exit__(self, kind, value, tb):
        if kind is None:
            self.finish("COMPLETED")
        elif issubclass(
            kind, (GeneratorExit, asyncio.CancelledError, KeyboardInterrupt)
        ):
            self.finish("CANCELLED")
        else:
            self.finish("ERROR")


def operation(telemetry, name, **attrs):
    if telemetry is None:
        return nullcontext()
    return _Operation(telemetry, name, attrs)
