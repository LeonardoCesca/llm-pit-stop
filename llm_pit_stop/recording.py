"""Opt-in recording of accepted text chunks and local, repeatable playback."""

import asyncio
import json
import math
import time
from collections.abc import AsyncIterable, AsyncIterator, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from .otel import Telemetry, operation
from ._benchmark_storage import export_target
from .contracts import FailureReason, SessionState
from .decoders import _object

_MAX_FILE = 64 * 1024 * 1024
_MAX_EVENTS = 250_000
_TERMINAL = {"PAUSED", "CANCELLED", "COMPLETED", "FAILED"}


def _speed(value):
    if value is not None and (
        type(value) not in (float, int) or not math.isfinite(value) or value <= 0
    ):
        raise ValueError("speed must be finite and positive")


@dataclass(frozen=True, slots=True)
class Recording:
    """Immutable relative timestamps and text. Save only in a trusted location."""

    events: tuple[tuple[int, str], ...] = field(repr=False)
    duration_ns: int
    state: str = "COMPLETED"
    failure: str | None = None

    def __post_init__(self):
        if type(self.state) is not str or self.state not in _TERMINAL:
            raise ValueError("invalid terminal state")
        if self.state == "FAILED":
            if not isinstance(self.failure, str) or self.failure not in set(
                FailureReason
            ):
                raise ValueError("invalid failure")
        elif self.failure is not None:
            raise ValueError("unexpected failure")
        if type(self.duration_ns) is not int or not 0 <= self.duration_ns < 2**63:
            raise ValueError("invalid duration")
        if type(self.events) is not tuple or len(self.events) > _MAX_EVENTS:
            raise ValueError("invalid events")
        prev = 0
        for pair in self.events:
            if type(pair) is not tuple or len(pair) != 2:
                raise ValueError("invalid event")
            t, text = pair
            if (
                type(t) is not int
                or not prev <= t <= self.duration_ns
                or type(text) is not str
                or not text
            ):
                raise ValueError("invalid timestamp or text")
            text.encode()
            prev = t

    @classmethod
    def capture(
        cls,
        source: Iterable[str],
        *,
        max_bytes: int = 1024 * 1024,
        telemetry: Telemetry | None = None,
    ) -> "Recording":
        """Consume a caller-owned iterable once. Propagate source errors."""
        with operation(telemetry, "record") as obs:
            rec = _Recorder(max_bytes)
            for chunk in source:
                rec.append(chunk)
            if obs is not None:
                obs.measure("recording.size", max_bytes - rec.remaining)
            return rec.snapshot()

    @classmethod
    async def acapture(
        cls,
        source: AsyncIterable[str],
        *,
        max_bytes: int = 1024 * 1024,
        telemetry: Telemetry | None = None,
    ) -> "Recording":
        with operation(telemetry, "record") as obs:
            rec = _Recorder(max_bytes)
            async for chunk in source:
                rec.append(chunk)
            if obs is not None:
                obs.measure("recording.size", max_bytes - rec.remaining)
            return rec.snapshot()

    @property
    def partial(self) -> bool:
        return self.state != "COMPLETED"

    @property
    def text(self) -> str:
        return "".join(part for _, part in self.events)

    def save(self, path: str | Path) -> None:
        data = dict(
            schema="llm-pit-stop/1",
            events=self.events,
            duration_ns=self.duration_ns,
            state=self.state,
            failure=self.failure,
        )
        if len(json.dumps(data)) > _MAX_FILE:
            raise ValueError("recording exceeds file limit")
        with export_target(path) as write:
            write(data)

    @classmethod
    def load(cls, path: str | Path) -> "Recording":
        with Path(path).open("rb") as f:
            raw = f.read(_MAX_FILE + 1)
        if len(raw) > _MAX_FILE:
            raise ValueError("recording exceeds file limit")
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_object)
        if (
            type(data) is not dict
            or set(data) != {"schema", "events", "duration_ns", "state", "failure"}
            or data["schema"] != "llm-pit-stop/1"
            or type(data["events"]) is not list
            or len(data["events"]) > _MAX_EVENTS
            or any(type(e) is not list or len(e) != 2 for e in data["events"])
        ):
            raise ValueError("invalid recording")
        return cls(
            tuple(map(tuple, data["events"])),
            data["duration_ns"],
            data["state"],
            data["failure"],
        )

    def _schedule(self, speed):
        start = time.monotonic()
        for offset, chunk in self.events:
            wait = (
                0.0
                if speed is None
                else offset / 1e9 / speed - (time.monotonic() - start)
            )
            yield wait, chunk

    def replay(
        self, *, speed: float | None = None, telemetry: Telemetry | None = None
    ) -> Iterator[str]:
        """A fresh synchronous cursor. None is instant. 1.0 uses original offsets."""
        _speed(speed)

        def play():
            with operation(telemetry, "replay"):
                for delay, chunk in self._schedule(speed):
                    if delay > 0:
                        time.sleep(delay)
                    yield chunk

        return play()

    def areplay(
        self, *, speed: float | None = None, telemetry: Telemetry | None = None
    ) -> AsyncIterator[str]:
        """A fresh asynchronous cursor with cancellable waits."""
        _speed(speed)

        async def play():
            with operation(telemetry, "replay"):
                for delay, chunk in self._schedule(speed):
                    await asyncio.sleep(max(0.0, delay))
                    yield chunk

        return play()


class _Recorder:
    def __init__(self, max_bytes):
        if type(max_bytes) is not int or max_bytes <= 0:
            raise ValueError("max_bytes must be a positive integer")
        self.remaining = max_bytes
        self.start = time.monotonic_ns()
        self.events = []

    def append(self, chunk):
        if not isinstance(chunk, str):
            raise TypeError("expected text")
        if not chunk:
            return
        if len(chunk) > self.remaining or len(self.events) >= _MAX_EVENTS:
            raise BufferError("recording limit")
        size = len(chunk.encode())
        if size > self.remaining:
            raise BufferError("recording limit")
        self.remaining -= size
        self.events.append((time.monotonic_ns() - self.start, str(chunk)))

    def snapshot(self, state=SessionState.COMPLETED, failure=None):
        return Recording(
            tuple(self.events),
            time.monotonic_ns() - self.start,
            state.value,
            failure.value if failure is not None else None,
        )
