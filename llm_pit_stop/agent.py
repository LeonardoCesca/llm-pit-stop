"""Durable, application-owned checkpoints for synchronous and async agent steps."""

import asyncio
import contextvars
import hashlib
import inspect
import json
import sqlite3
import time
import threading
import weakref
from collections import deque
from contextlib import contextmanager
from pathlib import Path

from .otel import operation

_MISSING = object()
_LIMIT = 1024 * 1024
_ASYNC_GATES = threading.local()


class _AsyncGate:
    """FIFO admission on one event loop; SQLite remains the cross-process lock."""

    def __init__(self):
        self.active = False
        self.waiters = deque()

    def reserve(self, loop):
        if not self.active:
            self.active = True
            return None
        waiter = loop.create_future()
        self.waiters.append(waiter)
        return waiter

    def release(self):
        while self.waiters:
            waiter = self.waiters.popleft()
            if not waiter.done():
                waiter.set_result(None)
                return
        self.active = False


def _async_gate(loop, path):
    # Only active calls retain a gate. No long-lived connections, tasks or
    # event loops are owned by AgentRun, including across asyncio.run calls.
    gates = getattr(_ASYNC_GATES, "gates", None)
    if gates is None:
        gates = _ASYNC_GATES.gates = weakref.WeakValueDictionary()
    key = (loop, path)
    gate = gates.get(key)
    if gate is None:
        gate = gates[key] = _AsyncGate()
    return gate


class CheckpointConflict(RuntimeError):
    """The step identity, workflow version or execution ownership conflicts."""


class RecoveryRequired(RuntimeError):
    """A previous attempt needs reconciliation or explicit safe retry."""


def _name(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 256:
        raise ValueError("IDs must be non-empty strings of at most 256 characters")
    return value


def _json(value):
    # Enforce a lossless JSON contract: no implicit tuple/key conversions or NaN.
    def validate(item):
        if type(item) is dict:
            for key, val in item.items():
                if type(key) is not str:
                    raise TypeError("JSON object keys must be strings")
                validate(val)
        elif type(item) is list:
            for val in item:
                validate(val)
        elif item is not None and type(item) not in (str, int, float, bool):
            raise TypeError("checkpoint values must be JSON data")

    validate(value)
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                         separators=(",", ":"))
    if len(encoded.encode("utf-8")) > _LIMIT:
        raise ValueError("checkpoint JSON exceeds 1 MiB")
    return encoded


def _digest(value):
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


class AgentRun:
    """Reopen a run with stable IDs and the same workflow version after a failure.

    Callbacks receive a stable idempotency key. Completed steps are replayed
    locally; interrupted steps are *not* automatically executed again.
    """

    def __init__(self, path, *, run_id: str, workflow_version: str, telemetry=None):
        if str(path) in ("", ":memory:"):
            raise ValueError("a persistent database path is required")
        self.path = Path(path).resolve()
        self.run_id = _name(run_id)
        self.workflow_version = _name(workflow_version)
        self.telemetry = telemetry
        with self._transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS pit_agent_runs (
                run_id TEXT PRIMARY KEY, version TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS pit_agent_steps (
                run_id TEXT NOT NULL, step_id TEXT NOT NULL, fingerprint TEXT NOT NULL,
                kind TEXT NOT NULL, retry_safe INTEGER NOT NULL, state TEXT NOT NULL,
                attempt INTEGER NOT NULL, result TEXT, updated_ns INTEGER NOT NULL,
                PRIMARY KEY (run_id, step_id))""")
            db.execute("""CREATE TABLE IF NOT EXISTS pit_agent_attempts (
                run_id TEXT NOT NULL, step_id TEXT NOT NULL, attempt INTEGER NOT NULL,
                state TEXT NOT NULL, started_ns INTEGER NOT NULL, ended_ns INTEGER,
                PRIMARY KEY (run_id, step_id, attempt))""")
            db.execute("INSERT OR IGNORE INTO pit_agent_runs VALUES (?, ?)",
                       (self.run_id, self.workflow_version))
            version = db.execute("SELECT version FROM pit_agent_runs WHERE run_id=?",
                                 (self.run_id,)).fetchone()[0]
            if version != self.workflow_version:
                raise CheckpointConflict("workflow version differs; use a new run ID")

    @contextmanager
    def _connection(self):
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA synchronous=FULL")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    @contextmanager
    def _transaction(self, *, write=True):
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db

    def _row(self, db, step_id):
        cursor = db.execute(
            "SELECT * FROM pit_agent_steps WHERE run_id=? AND step_id=?",
            (self.run_id, step_id))
        try:
            return cursor.fetchone()
        finally:
            cursor.close()

    def _claim(self, step_id, input, kind, retry_safe, retry_failed):
        _name(step_id)
        if type(retry_safe) is not bool or type(retry_failed) is not bool:
            raise TypeError("retry flags must be booleans")
        fingerprint = _digest([kind, retry_safe, input])
        key = _digest([self.run_id, self.workflow_version, step_id])
        # A DONE result is immutable. Read it without reserving the writer
        # lock, so an unrelated write cannot block completed-step replay.
        with self._connection() as db:
            row = self._row(db, step_id)
            if row is not None and row["state"] == "DONE":
                if row["fingerprint"] != fingerprint:
                    raise CheckpointConflict("step input, kind or retry policy changed")
                return None, json.loads(row["result"]), key
            # The SELECT ran in autocommit mode and its cursor was closed.
            # Recheck under the writer reservation before deciding to claim.
            db.execute("BEGIN IMMEDIATE")
            now = time.time_ns()
            # Insert the common new-step case without a second SELECT.
            # Only the primary-key conflict is ignored; other DB errors
            # remain visible. Existing state is checked under the write lock.
            inserted = db.execute(
                """INSERT INTO pit_agent_steps VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id, step_id) DO NOTHING""",
                (self.run_id, step_id, fingerprint, kind, retry_safe,
                 "RUNNING", 1, None, now))
            if inserted.rowcount == 1:
                attempt = 1
            else:
                row = self._row(db, step_id)
                if row is None:
                    raise CheckpointConflict("step disappeared during claim")
                if row["fingerprint"] != fingerprint:
                    raise CheckpointConflict("step input, kind or retry policy changed")
                if row["state"] == "DONE":
                    return None, json.loads(row["result"]), key
                if row["state"] != "READY" and not (
                    row["state"] == "FAILED" and retry_safe and retry_failed
                ):
                    raise RecoveryRequired(
                        f"step state {row['state']}; attempt {row['attempt']} needs recovery")
                attempt = row["attempt"] + 1
                db.execute("""UPDATE pit_agent_steps SET state='RUNNING',
                    attempt=?, updated_ns=? WHERE run_id=? AND step_id=?""",
                           (attempt, now, self.run_id, step_id))
            db.execute("INSERT INTO pit_agent_attempts VALUES (?, ?, ?, ?, ?, NULL)",
                       (self.run_id, step_id, attempt, "RUNNING", now))
            return attempt, None, key

    def _transition(self, db, step_id, attempt, state, result, attempt_state,
                    allowed):
        now = time.time_ns()
        placeholders = ", ".join("?" for _ in allowed)
        cursor = db.execute(
            f"""UPDATE pit_agent_steps SET state=?, result=?, updated_ns=?
            WHERE run_id=? AND step_id=? AND attempt=? AND state IN ({placeholders})""",
            (state, result, now, self.run_id, step_id, attempt, *allowed))
        if cursor.rowcount != 1:
            raise CheckpointConflict("attempt is no longer eligible for this transition")
        cursor = db.execute("""UPDATE pit_agent_attempts SET state=?, ended_ns=?
            WHERE run_id=? AND step_id=? AND attempt=?""",
                   (attempt_state, now, self.run_id, step_id, attempt))
        if cursor.rowcount != 1:
            raise CheckpointConflict("missing attempt history; journal cannot be trusted")

    def _finish(self, step_id, attempt, state, result=None):
        with self._transaction() as db:
            self._transition(db, step_id, attempt, state, result, state, ("RUNNING",))

    def _record_failure(self, step_id, attempt, state, exc):
        try:
            self._finish(step_id, attempt, state)
        except Exception as journal_error:
            # Preserve the original failure; the durable state is authoritative.
            exc.add_note("checkpoint failure: " + type(journal_error).__name__)

    @staticmethod
    def _observed_claim(obs, attempt):
        if obs is not None:
            if attempt is None:
                obs.measure("agent.cache_hits")
                obs.finish("REUSED")
            elif attempt > 1:
                obs.measure("agent.retries")

    def _sync(self, step_id, callback, input, kind, retry_safe, retry_failed):
        with operation(self.telemetry, "agent.step", kind=kind) as obs:
            try:
                attempt, cached, key = self._claim(
                    step_id, input, kind, retry_safe, retry_failed)
            except (CheckpointConflict, RecoveryRequired):
                if obs is not None:
                    obs.finish("BLOCKED")
                raise
            self._observed_claim(obs, attempt)
            if attempt is None:
                return cached
            returned = False
            try:
                value = callback(key)
                returned = True
                if inspect.iscoroutine(value):
                    value.close()
                    raise TypeError("async callbacks require astep or atool")
                result = _json(value)
                self._finish(step_id, attempt, "DONE", result)
            except BaseException as exc:
                # A returned callback may already have incurred costs or side
                # effects: an invalid/uncommitted result is not a safe retry.
                state = "FAILED" if not returned and isinstance(exc, Exception) else "UNCERTAIN"
                self._record_failure(step_id, attempt, state, exc)
                if obs is not None:
                    obs.finish(state)
                raise
            if obs is not None:
                obs.finish("COMPLETED")
            return json.loads(result)

    @staticmethod
    async def _wait_db_future(task, cancelled=None):
        while True:
            try:
                return await asyncio.shield(task), cancelled
            except asyncio.CancelledError as exc:
                if task.cancelled():
                    raise
                if cancelled is None:
                    cancelled = exc
            except Exception as exc:
                if cancelled is not None:
                    cancelled.add_note("checkpoint failure: " + type(exc).__name__)
                    raise cancelled from exc
                raise

    async def _db_call(self, fn, *args, cancel_before_start=False):
        """Finish an in-flight SQLite operation even if its caller is cancelled.

        Queue operations sharing the same database on the same event loop
        before occupying an executor thread. This avoids concurrent SQLite
        writer reservations and busy-timeout backoff. The worker is shielded;
        cancellation is returned separately from the durable result.
        """
        loop = asyncio.get_running_loop()
        gate = _async_gate(loop, self.path)
        waiter = gate.reserve(loop)
        owned = waiter is None
        cancelled = None
        try:
            if waiter is not None:
                if cancel_before_start:
                    # A claim that has not started can be abandoned promptly.
                    # A finish or reconciliation must still drain the queue.
                    await asyncio.shield(waiter)
                else:
                    _, cancelled = await self._wait_db_future(waiter)
                owned = True
            task = loop.run_in_executor(None, contextvars.copy_context().run, fn, *args)
            return await self._wait_db_future(task, cancelled)
        finally:
            if owned:
                gate.release()
            elif waiter is not None:
                # A private waiter normally cannot be cancelled. Do not
                # accidentally release someone else's reservation on failure.
                if waiter.done() and not waiter.cancelled():
                    gate.release()
                else:
                    waiter.cancel()

    async def _async(self, step_id, callback, input, kind, retry_safe, retry_failed):
        with operation(self.telemetry, "agent.step", kind=kind) as obs:
            try:
                (attempt, cached, key), cancelled = await self._db_call(
                    self._claim, step_id, input, kind, retry_safe, retry_failed,
                    cancel_before_start=True)
            except (CheckpointConflict, RecoveryRequired):
                if obs is not None:
                    obs.finish("BLOCKED")
                raise
            if cancelled is not None:
                if attempt is not None:
                    await self._db_call(self._record_failure, step_id, attempt,
                                        "UNCERTAIN", cancelled)
                if obs is not None:
                    obs.finish("UNCERTAIN" if attempt is not None else "CANCELLED")
                raise cancelled
            self._observed_claim(obs, attempt)
            if attempt is None:
                return cached
            returned = False
            try:
                value = await callback(key)
                returned = True
                result = _json(value)
                _, cancelled = await self._db_call(
                    self._finish, step_id, attempt, "DONE", result)
            except BaseException as exc:
                state = "FAILED" if not returned and isinstance(exc, Exception) else "UNCERTAIN"
                await self._db_call(self._record_failure, step_id, attempt, state, exc)
                if obs is not None:
                    obs.finish(state)
                raise
            if obs is not None:
                obs.finish("COMPLETED")
            if cancelled is not None:
                # The result is durable: never overwrite it with uncertainty.
                raise cancelled
            return json.loads(result)

    def step(self, step_id, callback, *, input=None, retry_safe=False, retry_failed=False):
        """Execute a JSON-returning callback or reuse its durable result."""
        return self._sync(step_id, callback, input, "step", retry_safe, retry_failed)

    def tool(self, step_id, callback, *, input=None, retry_safe=False, retry_failed=False):
        """Checkpoint a tool call; its idempotency key is stable across attempts."""
        return self._sync(step_id, callback, input, "tool", retry_safe, retry_failed)

    async def astep(self, step_id, callback, *, input=None, retry_safe=False, retry_failed=False):
        return await self._async(step_id, callback, input, "step", retry_safe, retry_failed)

    async def atool(self, step_id, callback, *, input=None, retry_safe=False, retry_failed=False):
        return await self._async(step_id, callback, input, "tool", retry_safe, retry_failed)

    def resolve(self, step_id, *, attempt: int, result=_MISSING, retry=False):
        """Reconcile a dead/failed attempt using a verified result or safe retry.

        The operator MUST verify that the former worker cannot still execute
        and that any external side effect has been reconciled before retrying.
        """
        _name(step_id)
        if type(attempt) is not int or attempt < 1 or type(retry) is not bool:
            raise ValueError("invalid attempt or retry flag")
        if retry == (result is not _MISSING):
            raise ValueError("provide exactly one of result or retry=True")
        with self._transaction() as db:
            self._transition(
                db, step_id, attempt, "READY" if retry else "DONE",
                None if retry else _json(result),
                "RETRY_AUTHORIZED" if retry else "RECONCILED",
                ("RUNNING", "UNCERTAIN", "FAILED"))

    def status(self):
        """Return metadata without stored inputs or outputs."""
        with self._transaction(write=False) as db:
            return [dict(row) for row in db.execute("""SELECT step_id, kind,
                retry_safe, state, attempt, updated_ns FROM pit_agent_steps
                WHERE run_id=? ORDER BY rowid""", (self.run_id,))]

    def history(self):
        """Return attempt metadata for this run, including reconciled attempts."""
        with self._transaction(write=False) as db:
            return [dict(row) for row in db.execute("""SELECT step_id, attempt,
                state, started_ns, ended_ns FROM pit_agent_attempts
                WHERE run_id=? ORDER BY rowid""", (self.run_id,))]
