"""Frame complete units and apply asynchronous semantic decisions before delivery."""

import asyncio
from collections.abc import AsyncIterable, Callable, Iterable, Iterator
from dataclasses import dataclass, field
from time import perf_counter, time_ns
from typing import cast

from .otel import Telemetry, operation
from .contracts import Adapter
from .decision import (
    Assessment, AssessmentFailure, Checkpoint, DecisionEngine, DecisionPolicy,
    EngineError, PolicyResult, SemanticMode, _model_id, _positive_int,
)
from .decoders import Invalid, Record, Unit, _DelimitedDecoder
from .decoders import _record as _parse_record
from .guard import AsyncGuardSession, RemoteHook, UsageHook, _AdapterSource, _timeout
from .guard_engine import GuardEvent, GuardReport, GuardState, _Engine, _STOP
from .rules import Action, Decision, Rule


@dataclass(frozen=True, slots=True)
class SemanticEvent:
    index: int
    status: str
    requested_model: str
    model: str | None
    probability: float | None
    threshold: float
    recommended: Action
    applied: Action
    reason: str
    duration_ms: float
    attempted: bool
    input_tokens: int | None
    output_tokens: int | None


@dataclass(frozen=True, slots=True)
class SemanticReport(GuardReport):
    mode: SemanticMode
    first_reason: str | None
    requested_model: str
    effective_model: str | None
    units_eligible: int
    units_assessed: int
    units_delivered: int
    units_without_assessment: int
    calls_attempted: int
    suggested_violations: int
    effective_actions: dict[str, int]
    failures: dict[str, int]
    approved_exceptions: int
    discarded_units: int
    evaluator_ms: float
    evaluator_input_tokens: int | None
    evaluator_output_tokens: int | None
    usage_complete: bool
    coverage_complete: bool
    observer_failures: int
    last_evaluation: SemanticEvent | None


@dataclass(frozen=True, slots=True, repr=False)
class _Frame(Record):
    passage: str = field(default="", repr=False)
    output: str = field(default="", repr=False)

    def __repr__(self) -> str:
        return "_Frame()"


class _SemanticDecoder(_DelimitedDecoder):
    def __init__(self, checkpoint: str, unit_bytes: int, buffer_bytes: int):
        super().__init__(unit_bytes)
        self._jsonl = checkpoint == "jsonl"
        self._buffer_bytes = buffer_bytes

    def feed(self, chunk: str | bytes) -> Iterator[Unit]:
        if not isinstance(chunk, str):
            yield Invalid("INVALID_CHUNK")
            return
        remaining = self._buffer_bytes - len(self._buffer)
        if len(chunk) > remaining:
            yield Invalid("BUFFER_LIMIT")
            return
        try:
            encoded = chunk.encode("utf-8")
        except UnicodeEncodeError:
            yield Invalid("INVALID_UTF8")
            return
        if len(encoded) > remaining:
            yield Invalid("BUFFER_LIMIT")
            return
        yield from self._checked(super().feed(encoded))

    def finish(self) -> Iterator[Unit]:
        yield from self._checked(super().finish())

    def _checked(self, units: Iterator[Unit]) -> Iterator[Unit]:
        for unit in units:
            if isinstance(unit, Invalid) and unit.reason == "RECORD_TOO_LARGE":
                yield Invalid("BUFFER_LIMIT")
            else:
                yield unit

    def _line(self, raw: bytes, delimiter: bytes) -> Iterator[Unit]:
        passage = raw.decode("utf-8")
        output = passage + delimiter.decode("ascii")
        if self._jsonl:
            record = next(_parse_record(raw), None)
            if isinstance(record, Record):
                yield _Frame(record.value, passage=passage, output=output)
            elif record is not None:
                yield record
            elif output:
                yield output
        elif passage and not passage.isspace():
            yield _Frame({"text": passage}, passage=passage, output=output)
        elif output:
            yield output


@dataclass(frozen=True, slots=True)
class _Settings:
    engine: DecisionEngine = field(repr=False)
    model: str
    context: str = field(repr=False)
    question: str = field(repr=False)
    policy: DecisionPolicy
    max_checks: int
    timeout_seconds: float
    max_context_bytes: int
    max_unit_bytes: int
    redact: Callable[[str, str], tuple[str, str]] | None = field(repr=False)


def _text_fits(name: str, text: str, byte_limit: int) -> None:
    if not isinstance(text, str):
        raise ValueError(f"{name} must be text")
    if len(text) > byte_limit:
        raise ValueError(f"{name} exceeds its byte limit")
    invalid_utf8 = False
    try:
        size = len(text.encode("utf-8"))
    except UnicodeEncodeError:
        invalid_utf8 = True
    if invalid_utf8:
        raise ValueError(f"{name} must encode as UTF-8")
    if size > byte_limit:
        raise ValueError(f"{name} exceeds its byte limit")


class SemanticGuard:
    """Reusable async configuration for a caller-owned decision engine."""

    def __init__(
        self, *, engine: DecisionEngine, model: str | None, context: str, question: str,
        checkpoint: str, threshold: float, action: Action | str, mode: SemanticMode | str,
        max_checks: int, timeout_ms: int, max_unit_bytes: int, max_record_bytes: int,
        max_context_bytes: int, max_question_bytes: int, max_buffer_bytes: int,
        rules: Iterable[Rule], redact: Callable[[str, str], tuple[str, str]] | None,
        on_decision: Callable[[SemanticEvent], None] | None,
        on_event: Callable[[GuardEvent], None] | None,
        telemetry: Telemetry | None = None,
    ):
        for name, limit in (
            ("max_unit_bytes", max_unit_bytes), ("max_record_bytes", max_record_bytes),
            ("max_context_bytes", max_context_bytes), ("max_question_bytes", max_question_bytes),
            ("max_buffer_bytes", max_buffer_bytes), ("max_checks", max_checks), ("timeout_ms", timeout_ms),
        ):
            _positive_int(name, limit)
        if checkpoint not in ("line", "jsonl"):
            raise ValueError("checkpoint must be line or jsonl")
        if not callable(getattr(engine, "evaluate", None)):
            raise TypeError("engine must provide async evaluate(checkpoint)")
        engine_model = getattr(engine, "model", None)
        requested = _model_id(model if model is not None else engine_model)
        if engine_model is not None and requested != engine_model:
            raise ValueError("model must match the engine's configured model")
        _text_fits("question", question, max_question_bytes)
        if not question.strip():
            raise ValueError("question must describe a violation")
        _text_fits("context", context, max_context_bytes)
        self._rules = tuple(rules)
        if any(not callable(rule) for rule in self._rules):
            raise TypeError("rules must be callable")
        for callback in (redact, on_decision, on_event):
            if callback is not None and not callable(callback):
                raise TypeError("callbacks must be callable")
        try:
            timeout_seconds = timeout_ms / 1000
        except OverflowError:
            timeout_seconds = float("inf")
        _timeout(timeout_seconds)
        unit_limit = min(max_unit_bytes, max_record_bytes) if checkpoint == "jsonl" else max_unit_bytes
        self._settings = _Settings(
            engine, requested, context, question, DecisionPolicy(threshold, action, mode), max_checks,
            timeout_seconds, max_context_bytes, unit_limit, redact,
        )
        self._checkpoint = checkpoint
        self._max_buffer = max_buffer_bytes
        self._on_decision = on_decision
        self._on_event = on_event
        self._telemetry = telemetry

    def wrap(
        self, source: AsyncIterable[str], *,
        cancel_remote: RemoteHook | None = None, provider_output_tokens: UsageHook | None = None,
        read_timeout: float | None = None, cleanup_timeout: float = 1.0,
    ) -> "SemanticSession":
        if not isinstance(source, AsyncIterable):
            raise TypeError("semantic guards require an async text source")
        _timeout(read_timeout)
        _timeout(cleanup_timeout)
        validate = getattr(self._settings.engine, "_validate_ready", None)
        if validate is not None:
            validate()
        decoder = _SemanticDecoder(self._checkpoint, self._settings.max_unit_bytes, self._max_buffer)
        engine = _SemanticEngine(decoder, self._rules, self._settings, self._on_decision, self._on_event)
        session = SemanticSession(AsyncGuardSession(
            engine, source, cancel_remote, provider_output_tokens, read_timeout, cleanup_timeout,
            before_delivery=engine.assess,
        ), engine)
        if self._telemetry is not None:
            engine.observer = operation(
                self._telemetry, "session", guard="semantic", mode=self._settings.policy.mode.value
            )
        return session

    awrap = wrap

    def wrap_adapter(
        self, adapter: Adapter, prompt: str, *,
        cancel_remote: RemoteHook | None = None, provider_output_tokens: UsageHook | None = None,
        read_timeout: float | None = None, cleanup_timeout: float = 1.0,
    ) -> "SemanticSession":
        return self.awrap(
            _AdapterSource(adapter, prompt), cancel_remote=cancel_remote,
            provider_output_tokens=provider_output_tokens, read_timeout=read_timeout,
            cleanup_timeout=cleanup_timeout,
        )


class SemanticSession:
    def __init__(self, driver: AsyncGuardSession, engine: "_SemanticEngine"):
        self._driver = driver
        self._engine = engine

    @property
    def report(self) -> SemanticReport:
        return self._engine.report

    @property
    def partial(self) -> str | bytes:
        return self._driver.partial

    async def resume(
        self, *, resolution: str | None = None, approve: bool | None = None
    ) -> None:
        """Approve or discard a paused unit without issuing another assessment."""
        if resolution is not None:
            if resolution not in ("approve", "discard") or approve is not None:
                raise ValueError("resolution must be approve or discard, without approve=")
            approve = resolution == "approve"
        self._driver.resume(approve=approve)

    def __aiter__(self) -> "SemanticSession":
        return self

    async def __anext__(self) -> str:
        return cast(str, await anext(self._driver))

    async def cancel(self) -> None:
        await self._driver.cancel()

    aclose = cancel

    async def __aenter__(self) -> "SemanticSession":
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> None:
        await self._driver.__aexit__(exc_type, exc, traceback)


class _SemanticEngine(_Engine):
    def __init__(self, decoder, rules, settings, on_decision, on_event):
        super().__init__(decoder, rules, Action.CANCEL, 0, None, on_event)
        self._settings = settings
        self._on_decision = on_decision
        self._eligible = self._assessed = self._delivered = self._attempts = self._violations = 0
        self._approved = self._discarded = self._full_usage = self._observer_failures = 0
        self._input_tokens: int | None = None
        self._output_tokens: int | None = None
        self._effective_model: str | None = None
        self._first_reason: str | None = None
        self._last_event: SemanticEvent | None = None
        self._evaluator_ms = 0.0
        self._evaluation_end_ns = 0
        self._auth_failed = self._manual_delivery = False
        self._actions = dict.fromkeys(Action, 0)
        self._failures: dict[str, int] = {}

    @property
    def report(self) -> SemanticReport:
        return SemanticReport(
            **super().report.to_dict(),
            mode=self._settings.policy.mode, first_reason=self._first_reason or self._decision.reason,
            requested_model=self._settings.model, effective_model=self._effective_model,
            units_eligible=self._eligible, units_assessed=self._assessed, units_delivered=self._delivered,
            units_without_assessment=self._eligible - self._assessed, calls_attempted=self._attempts,
            suggested_violations=self._violations, effective_actions=self._actions.copy(),
            failures=self._failures.copy(), approved_exceptions=self._approved, discarded_units=self._discarded,
            evaluator_ms=self._evaluator_ms, evaluator_input_tokens=self._input_tokens,
            evaluator_output_tokens=self._output_tokens, usage_complete=self._attempts == self._full_usage,
            coverage_complete=self.state is GuardState.COMPLETED and self._assessed == self._eligible,
            observer_failures=self._observer_failures, last_evaluation=self._last_event,
        )

    def _observe(self, callback, event) -> None:
        try:
            callback(event)
        except (Exception, asyncio.CancelledError):
            self._observer_failures += 1

    def _event(self, kind: str) -> None:
        if self._first_reason is None and self._decision.reason:
            self._first_reason = self._decision.reason
        if self.observer is not None:
            self._notify_telemetry(
                kind, usage_complete=self._attempts == self._full_usage,
                coverage_complete=self.state is GuardState.COMPLETED and self._assessed == self._eligible,
            )
        if self._on_event is not None:
            self._observe(self._on_event, GuardEvent(kind, self.report))

    def resume(self, approve: bool | None) -> None:
        if self.state is GuardState.PAUSED and self._pending is not None and type(approve) is bool:
            self._manual_delivery = approve
            if approve:
                self._approved += 1
            else:
                self._discarded += 1
        super().resume(approve)

    def _record(self, unit: Record) -> str | object:
        self._eligible += 1
        output = super()._record(unit)
        if output is _STOP:
            action = self._decision.action
            decision = PolicyResult(action, action, self._decision.reason or "LOCAL_DECISION")
            self._decision_event(decision, None, 0.0, attempted=False)
        return output

    def _deliver(self, record: Record) -> str | _Frame:
        frame = cast(_Frame, record)
        if self._manual_delivery:
            self._manual_delivery = False
            self._delivered += 1
            return frame.output
        return frame

    async def _evaluate(self, frame: _Frame) -> Assessment | AssessmentFailure:
        settings = self._settings
        if self._auth_failed:
            return AssessmentFailure.AUTH_ERROR
        if self._attempts >= settings.max_checks:
            return AssessmentFailure.BUDGET_EXHAUSTED
        context, passage = settings.context, frame.passage
        if settings.redact is not None:
            try:
                transformed = settings.redact(context, passage)
                if not isinstance(transformed, tuple) or len(transformed) != 2:
                    return AssessmentFailure.REDACTION_ERROR
                context, passage = transformed
                _text_fits("redacted context", context, settings.max_context_bytes)
                _text_fits("redacted passage", passage, settings.max_unit_bytes)
            except (Exception, asyncio.CancelledError):
                return AssessmentFailure.REDACTION_ERROR
        checkpoint = Checkpoint(self._eligible, passage, context, settings.question)
        self._attempts += 1
        loop = asyncio.get_running_loop()
        deadline = loop.time() + settings.timeout_seconds
        start = perf_counter()
        task = asyncio.current_task()
        cancellations = task.cancelling() if task is not None else 0
        try:
            async with asyncio.timeout_at(deadline) as timeout:
                result = await settings.engine.evaluate(checkpoint)
        except TimeoutError:
            result = AssessmentFailure.TIMEOUT
        except EngineError as error:
            result = error.reason
        except Exception:
            result = AssessmentFailure.ENGINE_ERROR
        finally:
            if self.observer is not None and self.observer.span is not None:
                self._evaluation_end_ns = time_ns()
            self._evaluator_ms += (perf_counter() - start) * 1000
        if task is not None and task.cancelling() > cancellations:
            raise asyncio.CancelledError
        if result is AssessmentFailure.AUTH_ERROR:
            self._auth_failed = True
        if timeout.expired() or loop.time() >= deadline:
            return AssessmentFailure.TIMEOUT
        return result if isinstance(result, (Assessment, AssessmentFailure)) else AssessmentFailure.INVALID_RESPONSE

    def _decision_event(
        self, decision: PolicyResult, assessment: Assessment | None, duration: float, *, attempted: bool
    ) -> None:
        self._actions[decision.applied] += 1
        event = SemanticEvent(
            self._eligible, "NO_ASSESSMENT" if assessment is None else "ASSESSED",
            self._settings.model, assessment.model if assessment else None,
            assessment.probability if assessment else None, self._settings.policy.threshold,
            decision.recommended, decision.applied, decision.reason, duration, attempted,
            assessment.input_tokens if assessment else None, assessment.output_tokens if assessment else None,
        )
        self._last_event = event
        if self.observer is not None:
            self.observer.decision(event, self._evaluation_end_ns)
        if self._on_decision is not None:
            self._observe(self._on_decision, event)

    async def assess(self, output: object) -> object:
        if not isinstance(output, _Frame):
            return output
        attempt_before, time_before = self._attempts, self._evaluator_ms
        try:
            result = await self._evaluate(output)
        except asyncio.CancelledError:
            self._failures["EXTERNAL_CANCEL"] = 1
            self._decision_event(
                PolicyResult(Action.PAUSE, Action.CANCEL, "EXTERNAL_CANCEL"), None,
                self._evaluator_ms - time_before, attempted=self._attempts > attempt_before,
            )
            raise
        decision = self._settings.policy.decide(result)
        assessment = None
        if isinstance(result, AssessmentFailure):
            self._failures[result.value] = self._failures.get(result.value, 0) + 1
        else:
            assessment = result
            self._assessed += 1
            self._effective_model = result.model
            if result.input_tokens is not None:
                self._input_tokens = (self._input_tokens or 0) + result.input_tokens
            if result.output_tokens is not None:
                self._output_tokens = (self._output_tokens or 0) + result.output_tokens
            if result.input_tokens is not None and result.output_tokens is not None:
                self._full_usage += 1
            if decision.recommended is not Action.CONTINUE:
                self._violations += 1
        self._decision_event(
            decision, assessment, self._evaluator_ms - time_before, attempted=self._attempts > attempt_before,
        )
        if decision.applied is Action.CONTINUE:
            self._delivered += 1
            return output.output
        if decision.applied is Action.PAUSE:
            self._pending = output
        self._decide(Decision(decision.applied, decision.reason, "semantic"))
        return _STOP
