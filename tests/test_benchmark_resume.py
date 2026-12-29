import asyncio
import json
from pathlib import Path

import pytest

from llm_pit_stop import Assessment, benchmark
from llm_pit_stop.__main__ import cli


@pytest.fixture
def data(tmp_path):
    p = tmp_path / "cases.json"
    p.write_text(
        json.dumps(
            [
                {
                    "text": f"passage-{i}",
                    "label": i % 2,
                    "question": "violation?",
                    "_guard": None,
                }
                for i in range(4)
            ]
        )
    )
    return p


@pytest.fixture
def calls(monkeypatch):
    pytest.importorskip("httpx")
    history = []

    class Fake:
        model = "pinned"

        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def evaluate(self, checkpoint):
            history.append(checkpoint.text.strip())
            if len(history) == 3:
                raise asyncio.CancelledError
            return Assessment(0.8, self.model, 10, 1)

    monkeypatch.setenv("TYPESAFE_API_KEY", "SENTINEL")
    monkeypatch.setattr(benchmark, "JevEngine", Fake)
    return history


def live(data, *args):
    return cli(
        [
            "benchmark",
            str(data),
            "--live",
            "--model",
            "pinned",
            "--budget",
            "4",
            "--usd-in",
            "1",
            "--usd-out",
            "1",
            *map(str, args),
        ]
    )


def test_durable_resume(data, calls, tmp_path):
    out = tmp_path / "run.json"
    log = Path(str(out) + ".sqlite3")
    assert live(data, "--out", out) == 130
    assert log.exists() and not out.exists()
    assert b"SENTINEL" not in log.read_bytes() and b"passage-" not in log.read_bytes()
    assert live(data, "--resume", log, "--model", "other") == 2
    original = data.read_bytes()
    data.write_bytes(original + b" ")
    assert live(data, "--resume", log) == 2
    data.write_bytes(original)
    assert len(calls) == 3
    assert live(data, "--resume", log, "--budget", 1, "--out", out) == 1
    assert calls == [f"passage-{i}" for i in range(4)]
    report = json.loads(out.read_text())
    assert report["status"] == "INCOMPLETE"
    assert report["engines"]["jev"]["metrics"][0]["coverage"] == 0.75
    assert report["new_attempts"] == 1
    final = tmp_path / "final.json"
    assert (
        live(data, "--resume", log, "--retry-uncertain", "--budget", 1, "--out", final)
        == 0
    )
    assert calls[-1] == "passage-2" and len(calls) == 5
    report = json.loads(final.read_text())
    assert report["attempts"] == 5 and report["new_attempts"] == 1
    assert report["engines"]["jev"]["input_tokens"] == 40
    assert not report["engines"]["jev"]["cost_complete"]
    assert live(data, "--resume", log, "--thresholds", 0.75) == 0
    assert len(calls) == 5


def test_marker_resume(data, tmp_path):
    log = tmp_path / "local.db"
    args = ["benchmark", str(data), "--stop-at", "passage"]
    assert cli([*args, "--checkpoint", str(log)]) == 0
    assert cli([*args, "--resume", str(log)]) == 0
    assert cli([*args, "--resume", str(log), "--stop-at", "new"]) == 2


def test_no_empty_output_or_reserved_keys(tmp_path):
    source = tmp_path / "scores.json"
    source.write_text('[{"label":0,"score":0.1,"_guard":null}]')
    out = tmp_path / "out.json"
    assert cli(["benchmark", str(source), "--out", str(out)]) == 0
    assert list(json.loads(out.read_text())["engines"]) == ["saved"]
    source.write_text("[]")
    bad = tmp_path / "bad.json"
    assert cli(["benchmark", str(source), "--out", str(bad)]) == 2
    assert not bad.exists()
