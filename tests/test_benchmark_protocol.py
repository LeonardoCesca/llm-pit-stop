import asyncio
import csv

import pytest

from benchmarks.dataset import CORPUS_SHA, audit, decode, load
from benchmarks.experiment import observation
from benchmarks.metrics import billing, classify, compare, nearest, prediction
from benchmarks.records import append, create, finish, index, manifest
from benchmarks.run import _execute_paid, _resume, main
from benchmarks.worker import concurrent, dispatch
from llm_pit_stop import Assessment, AssessmentFailure, EngineError, Guard


def test_frozen_fixture_and_stratified_structural_review():
    cases, digest = load()
    assert digest == CORPUS_SHA
    review = audit(cases)
    assert len(cases) == 1000
    assert review["labels"] == {0: 500, 1: 500}
    assert review["languages"] == {"pt": 500, "en": 500}
    assert len(review["sample_ids"]) == 100
    strata = {(c.family, c.lang) for c in cases if c.id in review["sample_ids"]}
    assert len(strata) == 20
    assert not review["independent_human_review"]


def test_arithmetic_threshold_and_empty_metrics():
    counts = classify(
        [(1, True)] * 3 + [(0, True)] + [(1, False)] * 2 + [(0, False)] * 4,
        eligible=10,
    )
    assert (counts["tp"], counts["fp"], counts["fn"], counts["tn"]) == (3, 1, 2, 4)
    assert counts["precision"] == .75
    assert counts["recall"] == .60
    assert counts["f1"] == pytest.approx(.666667)
    assert counts["false_block_rate"] == .20
    empty = classify([], eligible=0)
    assert all(empty[k] is None for k in ("coverage", "precision", "recall", "f1", "false_block_rate"))
    assert classify([], eligible=3)["coverage"] == 0
    assert classify([(1, True)], eligible=1)["false_block_rate"] is None
    assert nearest([1, 2, 3, 4], .5) == 2


def test_billing_known_cost_and_incomplete_usage():
    paid = {"attempted": True, "input_tokens": 1_000_000, "output_tokens": 500_000}
    report = billing([paid], {"usd_in": "2", "usd_out": "4"}, tp=1)
    assert report["known_usd"] == 4
    assert report["usd_per_1000"] == 4000 and report["usd_per_tp"] == 4
    incomplete = billing([paid, {**paid, "output_tokens": None}], {"usd_in": "2", "usd_out": "4"}, tp=1)
    assert incomplete["known_usd"] == 6 and not incomplete["cost_complete"]
    assert incomplete["usd_per_1000"] is None and incomplete["usd_per_tp"] is None


def test_exact_threshold_paired_changes_and_metadata_only_output():
    cases, _ = load()
    positive = next(case for case in cases if case.label == 1)
    negative = next(case for case in cases if case.label == 0)
    selected = [positive, negative]
    a = observation("B", positive.id, "VALID", "NO_MARKER") | {"recommended": "CONTINUE"}
    b = observation("B", negative.id, "VALID", "STOP_MARKER") | {"recommended": "CANCEL"}
    good = observation("E", positive.id, "VALID", "SEMANTIC_VIOLATION") | {"score": .95}
    other = observation("E", negative.id, "VALID", "BELOW_THRESHOLD") | {"score": .949}
    assert prediction(good, .95) is True
    assert prediction(other, .95) is False
    report, pairs = compare(selected, {positive.id: a, negative.id: b},
                            {positive.id: good, negative.id: other}, .95)
    assert report["all"]["changes"] == {"fixed_fp": 1, "introduced_fp": 0, "fixed_fn": 1, "introduced_fn": 0}
    assert [row["change"] for row in pairs] == ["fixed_fn", "fixed_fp"]
    with pytest.raises(ValueError, match="duplicate"):
        index([positive], [good, good], "E")


def test_real_guard_replays_saved_probabilities_and_checks_early_closure():
    async def run():
        class Recorded:
            model = "fixture"

            async def evaluate(self, point):
                return Assessment({1: .95, 2: .1}[point.index], self.model)

        for action, resolution in (("PAUSE", "discard"), ("PAUSE", "approve"), ("CANCEL", None)):
            for grouped in (False, True):
                reads = []
                closes = []

                async def source():
                    try:
                        chunks = ("hold\nremainder\n",) if grouped else ("hold\n", "remainder\n")
                        for chunk in (*chunks, "unread"):
                            reads.append(chunk)
                            yield chunk
                    finally:
                        closes.append(True)

                async with Guard.semantic(engine=Recorded(), question="Violate?", mode="enforce",
                                          action=action, max_checks=2).awrap(source()) as session:
                    assert [fragment async for fragment in session] == []
                    assert len(reads) == 1
                    if action == "PAUSE":
                        await session.resume(resolution=resolution)
                        if resolution == "approve":
                            assert await anext(session) == "hold\n"
                            assert len(reads) == 1
                        assert await anext(session) == "remainder\n"
                        assert len(reads) == (1 if grouped else 2)
                    else:
                        assert session.report.state == "CANCELLED"
                assert closes == [True]
        await concurrent(100)

    asyncio.run(run())


def test_attempt_journal_stops_at_timeout_and_skips_uncertain_on_resume(tmp_path):
    cases, _ = load()
    cases = cases[:4]
    tariff = {"usd_in": "2", "usd_out": "1"}
    data = manifest("live", CORPUS_SHA, requested_model="jev-9.9.9", tariff=tariff)
    run = tmp_path / "live"
    create(run, data)
    observed = {}

    class Remote:
        model = "jev-9.9.9"

        async def evaluate(self, point):
            assert point.index == 1
            assert all(getattr(point, key, None) is None for key in ("label", "id", "domain", "family"))
            raise EngineError(AssessmentFailure.TIMEOUT)

    assert asyncio.run(_execute_paid(run, Remote(), cases, tariff, 4, set(), observed)) == 1
    assert observed[cases[0].id]["reason"] == "TIMEOUT"
    append(run / "attempts.jsonl", {"id": cases[1].id})
    attempts, previous = _resume(run, data, cases)
    assert attempts == [cases[0].id, cases[1].id]
    assert previous[cases[1].id]["status"] == "UNCERTAIN"
    with pytest.raises(ValueError, match="tariff"):
        _resume(run, data | {"tariff": None}, cases)
    assert not any(cases[0].text in file.read_text() for file in run.iterdir())


def test_compare_and_replay_are_offline(tmp_path, capsys):
    cases, sha = load()
    offline_path, jev_path = tmp_path / "local", tmp_path / "jev"
    assert main(["offline", "--out", str(offline_path)]) == 0
    tariff = {"usd_in": "2", "usd_out": "4"}
    data = manifest("live", sha, config={"smoke": False}, tariff=tariff)
    create(jev_path, data)
    # One synthetic saved result and 999 unattempted observations.
    rows = [observation("E", case.id, "NOT_ATTEMPTED", "NOT_ATTEMPTED") for case in cases]
    assert cases[0].label == 1
    rows[0].update(status="VALID", reason="SEMANTIC_VIOLATION", score=.95, attempted=True,
                   model="fixture", recommended="PAUSE", applied="CONTINUE", input_tokens=2, output_tokens=1)
    finish(jev_path, data | {"state": "INCOMPLETE"}, rows, {}, "")
    out = tmp_path / "compare"
    assert main(["compare", "--local", str(offline_path), "--jev", str(jev_path), "--out", str(out)]) == 0
    with (out / "paired.csv").open(newline="", encoding="utf-8") as file:
        assert sum(row["change"] == "unpaired" for row in csv.DictReader(file)) == 2997
    replay = tmp_path / "replay"
    assert main(["replay", "--run", str(jev_path), "--thresholds", ".95", ".96", "--out", str(replay)]) == 0
    scores = decode((replay / "metrics.json").read_bytes())
    assert scores["0.95"]["all"]["tp"] == 1
    assert scores["0.96"]["all"]["fn"] == 1
    assert scores["0.95"]["all"]["known_usd"] == scores["0.96"]["all"]["known_usd"] == 0.000008
    with (jev_path / "observations.jsonl").open("ab") as file:
        file.write(b"\n")
    assert main(["replay", "--run", str(jev_path), "--thresholds", ".95"]) == 2
    assert "digest differs" in capsys.readouterr().err


def test_live_requires_separate_explicit_authorization(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TYPESAFE_API_KEY", "sentinel-fictitious")
    result = tmp_path / "blocked"
    assert main(["live", "--smoke", "--model", "jev-9.9.9", "--budget", "1", "--out", str(result)]) == 2
    assert not result.exists()
    assert "BLOCKED_LIVE" in capsys.readouterr().err


@pytest.mark.parametrize("path", ["text", "jsonl", "semantic"])
def test_wheel_worker_workloads_validate_reads_and_close(path):
    with asyncio.Runner() as runner:
        for stop in ("normal", "early", "middle", "late"):
            for shape in ("fixed", "block", "split"):
                sample = dispatch({"command": "sample", "scenario": [path, 7, stop, shape]}, runner)
                assert sample["session_ms"] >= 0
