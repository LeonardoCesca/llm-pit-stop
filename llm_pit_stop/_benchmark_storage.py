"""Durable, single-writer benchmark journal and no-clobber JSON export."""

import json
import os
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from pathlib import Path


@contextmanager
def export_target(path):
    """Check the destination before spending money. Publish only complete files."""
    if path is None:
        yield lambda report: None
        return
    path = Path(path)
    if os.path.lexists(path):
        raise FileExistsError
    with tempfile.NamedTemporaryFile(
        dir=path.parent, delete=False, mode="w", encoding="utf-8"
    ) as stream:
        tmp = Path(stream.name)
    try:

        def publish(report):
            with tmp.open("w", encoding="utf-8") as f:
                json.dump(report, f, allow_nan=False)
                f.flush()
                os.fsync(f.fileno())
            # Linking in the same directory is atomic and never replaces another writer.
            os.link(tmp, path)

        yield publish
    finally:
        tmp.unlink(missing_ok=True)


class Journal:
    """One durable reservation per attempt, including requests of unknown outcome."""

    def __init__(self, db, identity, resume):
        self.db = db
        db.execute("PRAGMA locking_mode=EXCLUSIVE")
        db.execute("PRAGMA synchronous=FULL")
        db.execute("BEGIN EXCLUSIVE")
        fingerprint = json.dumps(identity, sort_keys=True, allow_nan=False)
        if resume:
            if db.execute("SELECT identity FROM config").fetchall() != [(fingerprint,)]:
                raise ValueError("Checkpoint mismatch")
        else:
            db.execute("CREATE TABLE config(identity TEXT NOT NULL)")
            db.execute("INSERT INTO config VALUES (?)", (fingerprint,))
            db.execute(
                "CREATE TABLE attempts (seq INTEGER PRIMARY KEY, idx INTEGER NOT NULL, result TEXT)"
            )
        db.commit()
        self.latest = {}
        self.attempts = 0
        self.uncertain = False
        for idx, payload in db.execute("SELECT idx,result FROM attempts ORDER BY seq"):
            item = json.loads(payload) if payload is not None else None
            self.latest[idx] = item
            self.attempts += 1
            if item is None or item["score"] is None:
                self.uncertain = True
        self.previous = self.attempts

    def results(self):
        return [
            json.loads(payload)
            for (payload,) in self.db.execute(
                "SELECT result FROM attempts WHERE result IS NOT NULL"
            )
        ]

    def reserve(self, index):
        with self.db:
            cursor = self.db.execute("INSERT INTO attempts(idx) VALUES (?)", (index,))
        self.attempts += 1
        self.latest[index] = None
        return cursor.lastrowid

    def finish(self, index, seq, result):
        with self.db:
            self.db.execute(
                "UPDATE attempts SET result=? WHERE seq=?",
                (json.dumps(result, allow_nan=False), seq),
            )
        self.latest[index] = result


@contextmanager
def journal(path, resume, identity):
    if path is None:
        target = ":memory:"
    else:
        target = Path(path)
        if resume:
            if not target.is_file():
                raise ValueError("Missing checkpoint")
        else:
            with target.open("xb"):
                pass
    with closing(sqlite3.connect(target, timeout=0)) as db:
        yield Journal(db, identity, resume)
