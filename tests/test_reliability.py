"""Regression tests for the reliability patch; no provider credentials required."""
import asyncio
import sqlite3
import threading

import pytest

from llm_pit_stop import AgentRun, CheckpointConflict, Guard, RecoveryRequired


def run(tmp_path):
    return AgentRun(tmp_path / "run.db", run_id="order", workflow_version="1")


@pytest.mark.parametrize("async_callback", [False, True])
def test_returned_result_failure_never_retries_implicitly(tmp_path, async_callback):
    journal = run(tmp_path)
    calls = []
    def bad(key):
        calls.append(key)
        return object()

    async def bad_async(key):
        return bad(key)

    async def exercise():
        with pytest.raises(TypeError):
            await journal.atool("paid", bad_async, retry_safe=True)
        with pytest.raises(RecoveryRequired):
            await journal.atool("paid", bad_async, retry_safe=True, retry_failed=True)

    if async_callback:
        asyncio.run(exercise())
    else:
        with pytest.raises(TypeError):
            journal.tool("paid", bad, retry_safe=True)
        with pytest.raises(RecoveryRequired):
            journal.tool("paid", bad, retry_safe=True, retry_failed=True)
    assert len(calls) == 1
    assert journal.status()[0]["state"] == "UNCERTAIN"
    journal.resolve("paid", attempt=1, result={"verified": True})
    assert journal.tool("paid", lambda _: pytest.fail("duplicate"), retry_safe=True) == {"verified": True}


def test_failed_commit_preserves_uncertainty(tmp_path, monkeypatch):
    journal = run(tmp_path)
    finish = journal._finish

    def fail_once(step, attempt, state, result=None):
        if state == "DONE":
            raise sqlite3.OperationalError("simulated disk error")
        return finish(step, attempt, state, result)

    monkeypatch.setattr(journal, "_finish", fail_once)
    with pytest.raises(sqlite3.OperationalError):
        journal.tool("write", lambda _: "result", retry_safe=True)
    assert journal.status()[0]["state"] == "UNCERTAIN"
    assert journal.history()[0]["state"] == "UNCERTAIN"
    with pytest.raises(RecoveryRequired):
        journal.tool("write", lambda _: pytest.fail("duplicate"), retry_safe=True, retry_failed=True)


def test_journal_inconsistency_fails_closed(tmp_path):
    journal = run(tmp_path)

    def corrupt(_):
        with sqlite3.connect(journal.path) as db:
            db.execute("DELETE FROM pit_agent_attempts")
        return 1

    with pytest.raises(CheckpointConflict, match="missing attempt"):
        journal.step("work", corrupt)
    assert journal.status()[0]["state"] == "RUNNING"
    with pytest.raises(RecoveryRequired):
        journal.step("work", lambda _: pytest.fail("duplicate"))


def test_metadata_reads_do_not_require_writer_lock(tmp_path):
    journal = run(tmp_path)
    journal.step("work", lambda _: 1)
    with sqlite3.connect(journal.path, isolation_level=None) as blocker:
        blocker.execute("BEGIN IMMEDIATE")
        assert journal.status()[0]["state"] == "DONE"
        assert journal.history()[0]["state"] == "DONE"
        blocker.rollback()


@pytest.mark.parametrize("phase", ["claim", "commit"])
def test_async_sqlite_worker_cancel_is_safe(tmp_path, monkeypatch, phase):
    journal = run(tmp_path)
    entered, release = threading.Event(), threading.Event()
    calls = []

    def block():
        entered.set()
        if not release.wait(5):
            raise RuntimeError("test worker not released")

    original_claim, original_finish = journal._claim, journal._finish
    def claim(*args):
        block()
        return original_claim(*args)

    def finish(step, attempt, state, result=None):
        if state == "DONE":
            block()
        return original_finish(step, attempt, state, result)

    if phase == "claim":
        monkeypatch.setattr(journal, "_claim", claim)
    else:
        monkeypatch.setattr(journal, "_finish", finish)

    async def operation(key):
        calls.append(key)
        return 42

    async def scenario():
        task = asyncio.create_task(journal.astep("paid", operation, retry_safe=True))
        try:
            # The event loop remains responsive while the worker is blocked.
            assert await asyncio.wait_for(asyncio.to_thread(entered.wait, 2), 3)
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
            await asyncio.sleep(0)
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)

    asyncio.run(scenario())
    state = journal.status()[0]["state"]
    if phase == "claim":
        assert state == "UNCERTAIN"
        assert not calls
        with pytest.raises(RecoveryRequired):
            journal.step("paid", lambda _: pytest.fail("duplicate"), retry_safe=True)
    else:
        assert state == "DONE"
        assert len(calls) == 1
        assert journal.step("paid", lambda _: pytest.fail("duplicate"), retry_safe=True) == 42


@pytest.mark.parametrize("mode,expected", [
    ("confirmed", "CONFIRMED"), ("requested", "REQUESTED"),
    ("error", "FAILED"), ("timeout", "FAILED"), ("unsupported", "UNSUPPORTED")
])
def test_async_remote_cleanup_contract(mode, expected):
    async def scenario():
        events = []
        async def source():
            try:
                yield "approved [STOP]"
                yield "unread"
            finally:
                events.append("closed")

        async def remote():
            events.append("remote")
            if mode == "error":
                raise OSError("provider unavailable")
            if mode == "timeout":
                await asyncio.sleep(10)
            return mode == "confirmed"

        guard = Guard.text(stop_at="[STOP]")
        async with guard.awrap(source(), cancel_remote=None if mode == "unsupported" else remote,
                               cleanup_timeout=0.01) as session:
            assert "".join([part async for part in session]) == "approved "
            # Terminal cancel called again is harmless.
            await session.cancel()
        assert session.report.remote_cancel == expected
        assert session.report.local_close == "CLOSED"
        assert events.count("closed") == 1
        assert events.count("remote") == (0 if mode == "unsupported" else 1)

    asyncio.run(scenario())


def test_concurrent_independent_async_steps_reopen(tmp_path):
    journal = run(tmp_path)
    calls = []
    async def work(index, key):
        calls.append(index)
        await asyncio.sleep(0)
        return {"i": index}

    async def batch(active):
        return await asyncio.gather(*(
            active.astep(str(i), lambda key, i=i: work(i, key), input=i)
            for i in range(100)
        ))

    expected = [{"i": i} for i in range(100)]
    assert asyncio.run(batch(journal)) == expected
    assert sorted(calls) == list(range(100))
    assert asyncio.run(batch(run(tmp_path))) == expected
    assert len(calls) == 100
    assert len(journal.history()) == 100


def test_replay_under_unrelated_writer_reservation(tmp_path):
    journal = run(tmp_path)
    assert journal.step("already-done", lambda _: {"value": 42}, input=1) == {"value": 42}
    # A RESERVED lock permits readers, but not another BEGIN IMMEDIATE.
    with sqlite3.connect(journal.path, isolation_level=None) as db:
        db.execute("BEGIN IMMEDIATE")
        try:
            assert journal.step("already-done", lambda _: pytest.fail("duplicate"),
                                input=1) == {"value": 42}
            with pytest.raises(CheckpointConflict):
                journal.step("already-done", lambda _: pytest.fail("duplicate"), input=2)
            async def verify():
                async def callback(_):
                    pytest.fail("duplicate")
                assert await journal.astep("already-done", callback, input=1) == {"value": 42}
            asyncio.run(verify())
        finally:
            db.rollback()
    assert len(journal.history()) == 1


def test_async_direct_executor_preserves_context(tmp_path, monkeypatch):
    from contextvars import ContextVar

    journal = run(tmp_path)
    marker = ContextVar("request_marker", default=None)
    original_claim, original_finish = journal._claim, journal._finish
    observed = []

    def claim(*args):
        observed.append(marker.get())
        return original_claim(*args)

    def finish(*args):
        observed.append(marker.get())
        return original_finish(*args)

    monkeypatch.setattr(journal, "_claim", claim)
    monkeypatch.setattr(journal, "_finish", finish)

    async def scenario():
        token = marker.set("request-a")
        try:
            async def callback(_):
                assert marker.get() == "request-a"
                return 42
            assert await journal.astep("context", callback) == 42
        finally:
            marker.reset(token)

    asyncio.run(scenario())
    assert observed == ["request-a", "request-a"]


def test_cancel_queued_claim_does_not_reserve_or_block_other_database(tmp_path, monkeypatch):
    journal = run(tmp_path)
    # Distinct AgentRun objects targeting the same DB share one loop-local gate.
    other = AgentRun(journal.path, run_id="other", workflow_version="1")
    independent = AgentRun(tmp_path / "independent.db", run_id="another", workflow_version="1")
    entered, release = threading.Event(), threading.Event()
    original = journal._claim

    def hold_claim(*args):
        entered.set()
        if not release.wait(5):
            raise RuntimeError("test claim not released")
        return original(*args)

    monkeypatch.setattr(journal, "_claim", hold_claim)

    async def callback(_):
        return 42

    async def scenario():
        first = asyncio.create_task(journal.astep("first", callback))
        try:
            assert await asyncio.wait_for(asyncio.to_thread(entered.wait, 2), 3)
            queued = asyncio.create_task(other.astep("cancelled", callback))
            await asyncio.sleep(0)
            queued.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(queued, 1)
            assert not other.status()
            # Same-loop work in another database does not wait for this gate.
            assert await asyncio.wait_for(independent.astep("work", callback), 2) == 42
        finally:
            release.set()
        assert await asyncio.wait_for(first, 5) == 42
        assert await other.astep("next", callback) == 42
        assert [s["step_id"] for s in other.status()] == ["next"]

    asyncio.run(scenario())
