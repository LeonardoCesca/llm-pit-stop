"""Opt-in cancellation hooks for existing Guard sessions. No SDK imports."""

from collections.abc import Awaitable, Callable
from inspect import iscoroutinefunction
from typing import Any
from dataclasses import dataclass

CancelHook = Callable[[], bool | None | Awaitable[bool | None]]


@dataclass(frozen=True, slots=True, repr=False)
class _SyncCancel:
    """Prevent blocking an async guard with a synchronous SDK call."""

    invoke: Callable[[], bool | None]

    def __call__(self):
        return self.invoke()


def _request_id(value: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError("a non-empty request ID is required")
    return value


def openai_background(client: Any, response: Any) -> CancelHook:
    """Bind an OpenAI Responses background object to its own cancellation call.

    Use a sync client with wrap and an async client with awrap. The caller
    owns the client. Retries are disabled on the derived SDK client.
    """
    if getattr(response, "background", None) is not True:
        raise ValueError("OpenAI cancellation requires background=True")
    identifier = _request_id(getattr(response, "id", None))
    if not identifier.startswith("resp_") or not identifier[5:] or any(
        not c.isascii() or not (c.isalnum() or c in "_-") for c in identifier
    ):
        raise ValueError("invalid OpenAI response ID")
    cancel = client.with_options(max_retries=0).responses.cancel
    if not callable(cancel):
        raise TypeError("client must support responses.cancel")

    def verify(reply):
        if getattr(reply, "id", None) != identifier:
            raise ValueError("cancellation response ID mismatch")
        status = getattr(reply, "status", None)
        if status == "cancelled":
            return True
        if status in ("queued", "in_progress"):
            return None
        # A completed/failed response may have raced the cancellation.
        raise ValueError("provider did not report a cancellable or cancelled response")

    if iscoroutinefunction(cancel):
        async def async_hook():
            return verify(await cancel(identifier))

        return async_hook

    def sync_hook():
        return verify(cancel(identifier))

    return _SyncCancel(sync_hook)


def vllm_abort(engine: Any, request_id: str) -> CancelHook:
    """Bind one vLLM AsyncLLM request. abort() provides no terminal evidence."""
    identifier = _request_id(request_id)
    abort = getattr(engine, "abort", None)
    if not callable(abort):
        raise TypeError("engine must support abort(request_id)")

    async def hook():
        await abort(identifier)
        return None

    return hook
