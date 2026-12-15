import asyncio
from functools import wraps

import pytest

from llm_breakpoint import (
    AsyncIterableAdapter,
    Breakpoint,
    FailureReason,
    SessionState,
    TextStream,
    TransportState,
)


def scenario(test):
    @wraps(test)
    def run(*args, **kwargs):
        asyncio.run(asyncio.wait_for(test(*args, **kwargs), timeout=5))

    return run


async def wait_for_status(session, predicate):
    while not predicate(session.status()):
        await asyncio.sleep(0)
    return session.status()


async def settled(session):
    return await wait_for_status(
        session,
        lambda status: not status.worker_pending and not status.close_pending,
    )


class Adapter:
    def __init__(self, opener):
        self.opener = opener
        self.prompts = []

    async def open(self, prompt):
        self.prompts.append(prompt)
        return await self.opener(prompt)


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_invalid_buffer_limit(limit):
    with pytest.raises(ValueError, match="max_response_bytes"):
        Breakpoint(AsyncIterableAdapter(None), max_response_bytes=limit)


@pytest.mark.parametrize("timeout", [-1, float("inf"), float("nan")])
def test_invalid_cancel_timeout(timeout):
    with pytest.raises(ValueError, match="cancel_timeout"):
        Breakpoint(AsyncIterableAdapter(None), cancel_timeout=timeout)


@scenario
async def test_ready_and_cancel_before_start():
    def unexpected_open(prompt):
        pytest.fail("cancel before start must not open a stream")

    session = Breakpoint(AsyncIterableAdapter(unexpected_open))
    initial = session.status()
    assert initial.state is SessionState.READY
    assert initial.transport is TransportState.NOT_OPENED
    assert session.get_response() == ""
    with pytest.raises(RuntimeError, match="started"):
        await session.pause()

    await session.cancel()
    await session.cancel()
    await session.pause()
    assert session.status().state is SessionState.CANCELLED
    assert session.status().transport is TransportState.NOT_OPENED
    with pytest.raises(RuntimeError, match="READY"):
        await session.start("blocked")


@pytest.mark.parametrize("stop", ["pause", "cancel"])
@scenario
async def test_stop_before_worker_opens(stop):
    def unexpected_open(prompt):
        pytest.fail("the worker must not open after the session stops")

    session = Breakpoint(AsyncIterableAdapter(unexpected_open))
    await session.start("prompt")
    assert session.status().worker_pending
    assert session.status().transport is TransportState.NOT_OPENED
    with pytest.raises(RuntimeError, match="READY"):
        await session.start("duplicate")
    await getattr(session, stop)()
    status = await settled(session)
    assert status.state is {
        "pause": SessionState.PAUSED,
        "cancel": SessionState.CANCELLED,
    }[stop]
    assert status.transport is TransportState.NOT_OPENED


@scenario
async def test_complete_preserves_exact_text_and_snapshots():
    reading_tail = asyncio.Event()
    release_tail = asyncio.Event()
    prefix = '  {"item": "caf\u00e9 \U0001f600\n'
    suffix = "  \t"
    expected = prefix + suffix + suffix

    async def chunks(prompt):
        assert prompt == "prompt"
        yield prefix
        reading_tail.set()
        await release_tail.wait()
        yield suffix
        yield ""
        yield suffix

    session = Breakpoint(
        AsyncIterableAdapter(chunks),
        max_response_bytes=len(expected.encode("utf-8")),
    )
    await session.start("prompt")
    await reading_tail.wait()
    assert session.status().transport is TransportState.OPEN
    snapshot = session.get_response()
    release_tail.set()
    status = await settled(session)
    assert status.state is SessionState.COMPLETED
    assert status.transport is TransportState.CLOSED
    assert status.response_bytes == len(expected.encode("utf-8"))
    assert status.failure is None
    assert snapshot == prefix
    assert session.get_response() == expected

    await session.pause()
    await session.cancel()
    assert session.status() == status


@scenario
async def test_pause_before_first_fragment_waits_for_neither_read_nor_close():
    reading = asyncio.Event()
    close_started = asyncio.Event()
    release_close = asyncio.Event()
    close_calls = 0

    async def chunks():
        reading.set()
        await asyncio.Future()
        yield "late"

    async def close():
        nonlocal close_calls
        close_calls += 1
        close_started.set()
        await release_close.wait()

    iterator = chunks()

    async def open_stream(prompt):
        return TextStream(iterator, close)

    adapter = Adapter(open_stream)
    session = Breakpoint(adapter, cancel_timeout=0)
    await session.start("prompt")
    await reading.wait()
    await session.pause()
    await session.pause()
    assert session.get_response() == ""
    assert session.status().state is SessionState.PAUSED
    assert session.status().transport is TransportState.CLOSE_REQUESTED
    assert session.status().close_pending
    await close_started.wait()
    await session.cancel()
    await session.cancel()
    assert session.status().state is SessionState.CANCELLED
    assert not session.status().worker_pending
    assert session.status().close_pending
    release_close.set()
    assert (await settled(session)).transport is TransportState.CLOSED
    assert close_calls == 1
    assert adapter.prompts == ["prompt"]


@pytest.mark.parametrize("cooperates", [True, False])
@scenario
async def test_pause_during_open(cooperates):
    opening = asyncio.Event()
    interrupted = asyncio.Event()
    release_open = asyncio.Event()
    close_calls = 0

    async def chunks():
        pytest.fail("a late-opened stream must not be read")
        yield

    async def close():
        nonlocal close_calls
        close_calls += 1

    async def open_stream(prompt):
        opening.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            interrupted.set()
            if cooperates:
                raise
        await release_open.wait()
        return TextStream(chunks(), close)

    session = Breakpoint(Adapter(open_stream), cancel_timeout=0)
    await session.start("prompt")
    await opening.wait()
    assert session.status().transport is TransportState.OPENING
    await session.pause()
    await interrupted.wait()
    if not cooperates:
        await session.cancel()
        assert session.status().worker_pending
        assert session.status().close_pending
        assert session.status().transport is TransportState.CLOSE_REQUESTED
    release_open.set()
    status = await settled(session)
    if cooperates:
        assert status.state is SessionState.PAUSED
        assert status.transport is TransportState.UNKNOWN
        assert close_calls == 0
    else:
        assert status.state is SessionState.CANCELLED
        assert status.transport is TransportState.CLOSED
        assert close_calls == 1
    assert status.failure is None
    assert session.get_response() == ""


@pytest.mark.parametrize("stop", ["pause", "cancel"])
@pytest.mark.parametrize("late", ["fragment", "error", "eof"])
@scenario
async def test_terminal_request_wins_over_a_read_that_ignores_cancellation(stop, late):
    reading_tail = asyncio.Event()
    interrupted = asyncio.Event()
    release_read = asyncio.Event()

    async def chunks(prompt):
        yield "prefix\n"
        reading_tail.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            interrupted.set()
            await release_read.wait()
        if late == "fragment":
            yield "ignored"
        if late == "error":
            raise ValueError("private text")

    session = Breakpoint(AsyncIterableAdapter(chunks), cancel_timeout=0)
    await session.start("prompt")
    await reading_tail.wait()
    await getattr(session, stop)()
    await interrupted.wait()
    assert session.status().transport is TransportState.CLOSE_REQUESTED
    assert session.status().worker_pending
    assert session.status().close_pending
    assert session.get_response() == "prefix\n"

    release_read.set()
    status = await settled(session)
    assert status.state is {
        "pause": SessionState.PAUSED,
        "cancel": SessionState.CANCELLED,
    }[stop]
    assert status.transport is TransportState.CLOSED
    assert status.failure is None
    assert session.get_response() == "prefix\n"


@pytest.mark.parametrize("error", [OSError, asyncio.CancelledError])
@scenario
async def test_open_errors_are_sanitized(error, caplog, capsys):
    async def open_stream(prompt):
        raise error("private token")

    session = Breakpoint(Adapter(open_stream))
    await session.start("private prompt")
    status = await settled(session)
    assert status.state is SessionState.FAILED
    assert status.failure is FailureReason.PROVIDER_ERROR
    assert status.transport is TransportState.UNKNOWN
    assert session.get_response() == ""
    assert "private" not in repr(status)
    assert caplog.text == ""
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("invalid_stream", [None, object()])
@scenario
async def test_invalid_stream_handle_fails_during_open(invalid_stream):
    async def open_stream(prompt):
        return invalid_stream

    session = Breakpoint(Adapter(open_stream))
    await session.start("prompt")
    status = await settled(session)
    assert status.state is SessionState.FAILED
    assert status.failure is FailureReason.PROVIDER_ERROR
    assert status.transport is TransportState.UNKNOWN
    assert session.get_response() == ""


@pytest.mark.parametrize("close_error", [OSError, asyncio.CancelledError])
@scenario
async def test_read_and_close_errors_preserve_the_prefix(close_error):
    close_calls = 0

    async def chunks():
        yield "prefix"
        raise OSError("failed read")

    async def close():
        nonlocal close_calls
        close_calls += 1
        raise close_error("failed close")

    async def open_stream(prompt):
        return TextStream(chunks(), close)

    session = Breakpoint(Adapter(open_stream))
    await session.start("prompt")
    status = await settled(session)
    assert status.state is SessionState.FAILED
    assert status.failure is FailureReason.PROVIDER_ERROR
    assert status.transport is TransportState.CLOSE_FAILED
    await session.pause()
    await session.cancel()
    await session.cancel()
    with pytest.raises(RuntimeError, match="READY"):
        await session.start("duplicate")
    assert close_calls == 1
    assert session.get_response() == "prefix"
    assert session.status() == status


@pytest.mark.parametrize(
    ("bad_fragment", "reason"),
    [
        ("aaaaa", FailureReason.BUFFER_LIMIT),
        ("\U0001f600", FailureReason.BUFFER_LIMIT),
        (b"bytes", FailureReason.INVALID_FRAGMENT),
        ("\ud800", FailureReason.INVALID_FRAGMENT),
    ],
)
@scenario
async def test_rejects_entire_fragment_and_preserves_prefix(bad_fragment, reason):
    async def chunks(prompt):
        yield "\u00e9"
        yield bad_fragment
        pytest.fail("the worker must stop reading after failure")

    session = Breakpoint(AsyncIterableAdapter(chunks), max_response_bytes=5)
    await session.start("prompt")
    status = await settled(session)
    assert status.state is SessionState.FAILED
    assert status.failure is reason
    assert status.response_bytes == 2
    assert status.transport is TransportState.CLOSED
    assert session.get_response() == "\u00e9"


@scenario
async def test_cancel_caller_can_be_cancelled_without_interrupting_cleanup():
    opening = asyncio.Event()
    close_started = asyncio.Event()
    release_close = asyncio.Event()

    async def chunks():
        opening.set()
        await asyncio.Future()
        yield "late"

    async def close():
        close_started.set()
        await release_close.wait()

    async def open_stream(prompt):
        return TextStream(chunks(), close)

    session = Breakpoint(Adapter(open_stream))
    await session.start("prompt")
    await opening.wait()
    caller = asyncio.create_task(session.cancel())
    await close_started.wait()
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    assert session.status().close_pending
    release_close.set()
    assert (await settled(session)).transport is TransportState.CLOSED


@scenario
async def test_shared_adapter_concurrent_sessions_with_deterministic_races():
    async def chunks(label):
        yield label
        tail_requests[label].set()
        await tail_releases[label].wait()
        if label.endswith("error"):
            raise OSError("failed read")
        yield " tail"

    outcomes = {
        "pause": SessionState.PAUSED,
        "complete": SessionState.COMPLETED,
        "error": SessionState.FAILED,
        "cancel": SessionState.CANCELLED,
    }
    labels = [f"{index} {outcome}" for index in range(32) for outcome in outcomes]
    tail_requests = {label: asyncio.Event() for label in labels}
    tail_releases = {label: asyncio.Event() for label in labels}
    adapter = AsyncIterableAdapter(chunks)

    async def run_session(label):
        session = Breakpoint(adapter)
        await session.start(label)
        await tail_requests[label].wait()
        outcome = label.split()[1]
        snapshot = session.get_response()
        tail_releases[label].set()
        if outcome == "pause":
            await session.pause()
        if outcome == "cancel":
            await session.cancel()
        assert (await settled(session)).state is outcomes[outcome]
        assert snapshot == label
        expected = label + " tail" if outcome == "complete" else label
        assert session.get_response() == expected

    await asyncio.gather(*(run_session(label) for label in labels))
