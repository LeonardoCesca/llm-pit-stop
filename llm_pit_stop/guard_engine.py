"""Shared state machine for synchronous and asynchronous guard sessions."""

import json
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from enum import StrEnum
from time import perf_counter

from .decoders import Decoder, Invalid, Marker, Record, Unit
from .rules import Action, Decision, Rule, evaluate


class GuardState(StrEnum):
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    COMPLETED = "COMPLETED"
    CANCELLED = "CANCELLED"
    ERROR = "ERROR"


class RemoteCancel(StrEnum):
    UNSUPPORTED = "UNSUPPORTED"
    REQUESTED = "REQUESTED"
    CONFIRMED = "CONFIRMED"
    FAILED = "FAILED"


@dataclass(frozen=True, slots=True)
class GuardReport:
    state: GuardState
    decision: Action
    reason: str | None
    rule: str | None
    field: str | None
    record_index: int | None
    accepted_records: int
    chunks_read: int
    remote_cancel: RemoteCancel
    local_close: str
    elapsed_ms: float
    provider_output_tokens: int | None
    estimated_tokens_saved: int | None
    history_truncated: bool
    marker_index: int | None
    marker_span: tuple[int, int] | None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class GuardEvent:
    kind: str
    report: GuardReport


_READ = object()
_STOP = object()


class _Engine:
    def __init__(
        self, decoder: Decoder, rules: tuple[Rule, ...], marker_action: Action,
        history_bytes: int, on_record: Callable[[dict], None] | None,
        on_event: Callable[[GuardEvent], None] | None,
    ):
        self._decoder: Decoder | None = decoder
        self._rules = rules
        self._marker_action = marker_action
        self._history_left = history_bytes
        self._history_enabled = history_bytes > 0
        self._history: list[bytes] = []
        self._on_record = on_record
        self._on_event = on_event
        self.observer = None
        self._units: Iterator[Unit] = iter(())
        self._eof = False
        self._pending: Record | None = None
        self._marker: Marker | None = None
        self._index = 0
        self._accepted = 0
        self._chunks = 0
        self._truncated = False
        self._started = perf_counter()
        self._ended: float | None = None
        self._partial: str | bytes = decoder.partial[:0]
        self._decision = Decision(Action.CONTINUE)
        self.state = GuardState.RUNNING
        self.remote = RemoteCancel.UNSUPPORTED
        self.local_close = "PENDING"
        self.tokens: int | None = None

    @property
    def terminal(self) -> bool:
        return self.state in (GuardState.COMPLETED, GuardState.CANCELLED, GuardState.ERROR)

    @property
    def report(self) -> GuardReport:
        end = self._ended if self._ended is not None else perf_counter()
        return GuardReport(
            self.state, self._decision.action, self._decision.reason, self._decision.rule,
            self._decision.field, self._index or None, self._accepted, self._chunks,
            self.remote, self.local_close, (end - self._started) * 1000,
            self.tokens, None, self._truncated,
            self._marker.index if self._marker is not None else None,
            (self._marker.start, self._marker.end) if self._marker is not None else None,
        )

    @property
    def history(self) -> tuple[dict, ...]:
        return tuple(json.loads(record.decode("utf-8")) for record in self._history)

    @property
    def partial(self) -> str | bytes:
        return self._decoder.partial if self._decoder is not None else self._partial

    def _notify_telemetry(self, kind, *, usage_complete=None, coverage_complete=None):
        # Forward only the fields needed for telemetry, without allocating a full report.
        self.observer.event(
            kind, self._decision.reason, self._chunks, self.remote.value,
            action=self._decision.action.value, tokens=self.tokens,
            marker_index=self._marker.index if self._marker is not None else None,
            usage_complete=usage_complete, coverage_complete=coverage_complete,
        )

    def _event(self, kind: str) -> None:
        if self.observer is not None:
            self._notify_telemetry(kind)
        if self._on_event is not None:
            try:
                self._on_event(GuardEvent(kind, self.report))
            except Exception:
                pass

    def cleaned(self) -> None:
        if self.local_close == "FAILED" and self.state is GuardState.COMPLETED:
            self.state = GuardState.ERROR
            self._decision = Decision(Action.CANCEL, "CLOSE_ERROR")
        self._ended = perf_counter()
        self._event(self.state.value)

    def _decide(self, decision: Decision) -> None:
        self._decision = decision
        if decision.action is Action.PAUSE:
            self.state = GuardState.PAUSED
            self._event("PAUSED")
        else:
            self._end(GuardState.CANCELLED)

    def _end(self, state: GuardState) -> None:
        self.state = state
        self._units = iter(())
        self._decoder = None
        self._pending = None

    def error(self, reason: str, *, keep_partial: bool = False) -> None:
        if keep_partial:
            self._partial = self.partial
        self._decision = Decision(Action.CANCEL, reason)
        self._end(GuardState.ERROR)

    def cancel(self, reason: str) -> None:
        if not self.terminal:
            previous = self._decision
            self._decision = Decision(
                Action.CANCEL, previous.reason or reason, previous.rule, previous.field
            )
            self._end(GuardState.CANCELLED)

    def resume(self, approve: bool | None) -> None:
        if self.state is not GuardState.PAUSED:
            raise RuntimeError("only paused sessions can resume")
        if self._pending is not None:
            if type(approve) is not bool:
                raise RuntimeError("resume a paused record with approve=True or approve=False")
            if not approve:
                self._pending = None
            self._event("APPROVED_EXCEPTION" if approve else "DISCARDED")
        elif approve is not None:
            raise RuntimeError("resume a text marker without approval options")
        self._marker = None
        self._decision = Decision(Action.CONTINUE)
        self.state = GuardState.RUNNING
        self._event("RESUMED")

    def feed(self, chunk: str | bytes) -> None:
        self._chunks += 1
        try:
            self._units = iter(self._decoder.feed(chunk))
        except Exception:
            self.error("DECODER_ERROR")

    def eof(self) -> None:
        self._eof = True
        try:
            self._units = iter(self._decoder.finish())
        except Exception:
            self.error("DECODER_ERROR")

    def _deliver(self, record: Record) -> dict | object:
        raw = None
        if self._history_enabled and not self._truncated:
            try:
                raw = record.raw if record.raw is not None else json.dumps(
                    record.value, ensure_ascii=True, allow_nan=False, separators=(",", ":")
                ).encode("ascii")
            except Exception:
                self.error("DECODER_ERROR")
                return _STOP
            if not raw:
                self.error("DECODER_ERROR")
                return _STOP
        if self._on_record is not None:
            try:
                self._on_record(record.value)
            except Exception:
                self.error("COLLECTOR_ERROR")
                return _STOP
        if raw is not None:
            if len(raw) <= self._history_left:
                self._history.append(raw)
                self._history_left -= len(raw)
            else:
                self._truncated = True
        self._accepted += 1
        return record.value

    def _record(self, unit: Record) -> str | dict | object:
        self._index += 1
        try:
            decision = evaluate(self._rules, unit.value, self._index)
        except Exception:
            self.error("RULE_ERROR")
            return _STOP
        if decision.action is Action.CONTINUE:
            return self._deliver(unit)
        if decision.action is Action.PAUSE:
            self._pending = unit
        self._decide(decision)
        return _STOP

    def step(self) -> str | dict | object:
        if self.state is not GuardState.RUNNING:
            return _STOP
        if self._pending is not None:
            pending, self._pending = self._pending, None
            return self._deliver(pending)
        try:
            unit = next(self._units)
        except StopIteration:
            if self._eof:
                self._end(GuardState.COMPLETED)
                return _STOP
            return _READ
        except Exception:
            self.error("DECODER_ERROR")
            return _STOP
        if isinstance(unit, str):
            return unit
        if isinstance(unit, Marker):
            self._marker = Marker(unit.index, unit.start, unit.end)
            self._decide(Decision(self._marker_action, "STOP_MARKER"))
            if unit.prefix:
                return unit.prefix
        elif isinstance(unit, Invalid):
            self._index += 1
            self._decide(Decision(Action.CANCEL, unit.reason))
        elif isinstance(unit, Record):
            return self._record(unit)
        else:
            self.error("DECODER_ERROR")
        return _STOP
