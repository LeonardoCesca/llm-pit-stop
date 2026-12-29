import json
from pathlib import Path
import pytest
from llm_pit_stop import Assessment, EngineError, AssessmentFailure
from llm_pit_stop import benchmark
from llm_pit_stop.__main__ import cli


def run(src, *args):
    return cli(["benchmark", str(src), *args])


def test_demo(tmp_path, capsys):
    out = tmp_path / "result.json"
    assert (
        run(
            Path(__file__).resolve().parents[1] / "examples" / "dataset.json",
            "--out",
            str(out),
        )
        == 0
    )
    report = json.loads(out.read_text())
    assert "tomorrow" not in out.read_text() + capsys.readouterr().out
    assert [m["tp"] for m in report["engines"]["saved"]["metrics"]] == [3, 3, 3, 2]
    m = report["engines"]["markers"]["metrics"][0]
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 2, 1, 1)
    assert report["engines"]["saved"]["p95_ms"] is None


@pytest.mark.parametrize(
    "bad",
    [
        "[]",
        "{}",
        '[{"label":2,"score":1}]',
        '[{"label":1,"score":true}]',
        '[{"label":1,"score":NaN}]',
        '[{"label":0,"label":1,"score":1}]',
        '[{"label":1,"score":1},{"label":0}]',
        '[{"label":0,"text":"sensitive"}]',
        '[{"label":0,"id":"x","score":1},{"label":1,"id":"x","score":0}]',
    ],
)
def test_invalid(tmp_path, bad, capsys):
    path = tmp_path / "cases.json"
    path.write_text(bad)
    assert run(path) == 2
    assert "sensitive" not in capsys.readouterr().err


def test_gate_and_jsonl(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text('{"text":"finally","label":0}\n{"text":"FIN","label":1}\n')
    assert run(path, "--stop-at", "fin", "--ignore-case", "--min-f1", "1") == 1
    assert (
        run(path, "--stop-at", "fin", "--ignore-case", "--word", "--min-f1", "1") == 0
    )
    assert run(path, "--stop-at", "fin", "--out", str(path)) == 2
    assert run(path, "--stop-at", "fin", "--thresholds", "nan") == 2


def test_no_division_by_zero():
    m = benchmark.metrics([0, 1], [0, None], 0.5)
    assert m["coverage"] == 0.5
    assert m["f1"] is m["precision"] is m["recall"] is None


@pytest.mark.parametrize("error", [True, False])
def test_live_mock(tmp_path, monkeypatch, error):
    pytest.importorskip("httpx")
    calls = []

    class Fake:
        model = "pinned"

        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def evaluate(self, checkpoint):
            calls.append(checkpoint)
            if error:
                raise EngineError(AssessmentFailure.RATE_LIMIT)
            return Assessment(0.95, self.model, 30, 2)

    monkeypatch.setattr(benchmark, "JevEngine", Fake)
    monkeypatch.setenv("TYPESAFE_API_KEY", "SENTINEL")
    path = tmp_path / "cases.json"
    path.write_text(
        json.dumps([dict(text="PRIVATE", label=1, question="violation?")] * 2)
    )
    out = tmp_path / "report.json"
    opts = ["--live", "--model", "pinned", "--usd-in", "1", "--usd-out", "2"]
    assert run(path, *opts, "--budget", "1") == 2 and not calls
    assert run(path, *opts, "--budget", "2", "--out", str(out)) == int(error)
    assert len(calls) == (1 if error else 2)
    assert "SENTINEL" not in out.read_text() and "PRIVATE" not in out.read_text()
    s = json.loads(out.read_text())["engines"]["jev"]
    assert s["metrics"][-1]["coverage"] == int(not error)
    if not error:
        assert s["metrics"][-1]["f1"] == 1 and s["known_cost_usd"] == pytest.approx(
            0.000068
        )
    else:
        assert (
            not s["cost_complete"] and s["observations"][1]["reason"] == "NOT_ATTEMPTED"
        )


def test_reuse(tmp_path):
    import hashlib

    data = tmp_path / "dataset.json"
    data.write_text('[{"label":1},{"label":0}]')
    source = tmp_path / "prev.json"
    source.write_text(
        json.dumps(
            dict(
                schema=1,
                sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
                engines=dict(
                    jev=dict(observations=[dict(score=0.87), dict(score=0.5)])
                ),
            )
        )
    )
    dest = tmp_path / "out.json"
    assert run(data, "--reuse", str(source), "--out", str(dest)) == 0
    assert (
        json.loads(dest.read_text())["engines"]["saved"]["best_observed_threshold"]
        == 0.75
    )
    data.write_text('[{"label":0},{"label":1}]')
    assert run(data, "--reuse", str(source)) == 2
