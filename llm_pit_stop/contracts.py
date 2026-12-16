"""Public types for text streams and session status."""

from collections.abc import AsyncIterable, Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol


class SessionState(StrEnum):
    READY = "READY"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    COMPLETED = "COMPLETED"
    CANCELLED = "CANCELLED"
    FAILED = "FAILED"


class TransportState(StrEnum):
    NOT_OPENED = "NOT_OPENED"
    OPENING = "OPENING"
    OPEN = "OPEN"
    CLOSE_REQUESTED = "CLOSE_REQUESTED"
    CLOSED = "CLOSED"
    CLOSE_FAILED = "CLOSE_FAILED"
    UNKNOWN = "UNKNOWN"


class FailureReason(StrEnum):
    PROVIDER_ERROR = "PROVIDER_ERROR"
    INVALID_FRAGMENT = "INVALID_FRAGMENT"
    BUFFER_LIMIT = "BUFFER_LIMIT"


@dataclass(frozen=True, slots=True)
class SessionStatus:
    state: SessionState
    transport: TransportState
    failure: FailureReason | None
    response_bytes: int
    worker_pending: bool
    close_pending: bool


@dataclass(frozen=True, slots=True)
class TextStream:
    """Text chunks with an optional local close operation.

    The session calls close at most once, after iteration has stopped.
    """

    chunks: AsyncIterable[str]
    close: Callable[[], Awaitable[None]] | None = None


class Adapter(Protocol):
    """Open caller-configured streams without exposing provider details to the core."""

    async def open(self, prompt: str) -> TextStream:
        """Open a stream and transfer its ownership to the session.

        If open raises or is cancelled before returning, the adapter owns
        cleanup of any resources it acquired.
        """
        ...
