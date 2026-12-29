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
