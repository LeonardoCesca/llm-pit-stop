import json

import pytest

from llm_pit_stop import Benchmark
from llm_pit_stop.__main__ import cli


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "binary.json"
    path.write_text(
        json.dumps(
            [{"text": s, "label": i % 2} for i, s in enumerate(["A", "B", "C", "D"])]
        )
    )
    return path


def test_python_pause_and_resume(source, tmp_path):
    checkpoint = tmp_path / "checkpoint.db"
    report = tmp_path / "report.json"
    calls = []

    def rule(s):
        calls.append(s)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return s in ("B", "D")

    with pytest.raises(KeyboardInterrupt):
        Benchmark.run(source, rule, rule_id="v1", checkpoint=checkpoint, out=report)
    assert not report.exists()
    with pytest.raises(ValueError):
        Benchmark.run(source, rule, rule_id="v2", resume=checkpoint)
    partial = Benchmark.run(source, rule, rule_id="v1", resume=checkpoint)
    assert partial["status"] == "INCOMPLETE" and calls == list("ABCD")
    result = Benchmark.run(
        source, rule, rule_id="v1", resume=checkpoint, retry_uncertain=True, out=report
    )
    assert calls == list("ABCDC")
    assert result["engines"]["python"]["new_attempts"] == 1
    assert result["engines"]["python"]["metrics"][0]["f1"] == 1
    again = Benchmark.run(
        source, rule, rule_id="v1", resume=checkpoint, thresholds=[0.3]
    )
    assert again["engines"]["python"]["new_attempts"] == 0
    assert len(calls) == 5


def test_offline_comparison(source, tmp_path, capsys):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    Benchmark.run(source, lambda text: text in "AB", out=a)
    Benchmark.run(source, lambda text: 0.8 if text in "BD" else 0.1, out=b)
    d = Benchmark.compare(a, b, threshold=0.8)
    assert d["fixed"] == [1, 4] and d["regressed"] == [] and d["delta"]["f1"] == 0.5
    assert cli(["benchmark-compare", str(b), str(a), "--threshold", "0.8"]) == 0
    assert json.loads(capsys.readouterr().out)["regressed"] == [1, 4]
    source.write_bytes(source.read_bytes() + b" ")
    c = tmp_path / "c.json"
    Benchmark.run(source, lambda text: True, out=c)
    assert cli(["benchmark-compare", str(c), str(a)]) == 2
    report = json.loads(b.read_text())
    report["engines"]["python"]["observations"][0]["score"] = None
    b.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        Benchmark.compare(a, b)


def test_compare_two_engines(source, tmp_path):
    rows = json.loads(source.read_text())
    for r in rows:
        r["markers"] = ["B"]
    source.write_text(json.dumps(rows))
    out = tmp_path / "report.json"
    Benchmark.run(source, lambda s: s in "BD", out=out)
    with pytest.raises(ValueError):
        Benchmark.compare(out, out)
    result = Benchmark.compare(out, out, before_engine="markers", after_engine="python")
    assert result["fixed"] == [4]


@pytest.mark.parametrize("score", [-0.1, 1.1, float("nan"), "yes", None])
def test_invalid_rule(source, score):
    with pytest.raises(ValueError):
        Benchmark.run(source, lambda _: score)


def test_new_output_only(source, tmp_path):
    with pytest.raises(FileExistsError):
        Benchmark.run(source, lambda _: pytest.fail("called"), out=source)
    with pytest.raises(ValueError):
        Benchmark.run(source, lambda _: True, checkpoint=tmp_path / "db")
