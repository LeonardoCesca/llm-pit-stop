import asyncio

from examples.evaluate_semantic import (
    Observation, jev_report, literal_report, load_corpus, summarize, tune_threshold,
)
from llm_pit_stop import Assessment, AssessmentFailure, EngineError


def test_corpus_partitions_and_literal_result():
    cases, languages, version = load_corpus()
    assert version == 1 and set(languages) == {"en", "pt"}
    tune = {case.id.rsplit(".", 1)[0] for case in cases if case.split == "tune"}
    held_out = {case.id.rsplit(".", 1)[0] for case in cases if case.split == "test"}
    assert tune.isdisjoint(held_out)
    assert len([case for case in cases if case.violation is None]) == 2
    report = literal_report(cases, languages)
    assert [report["test"][metric] for metric in ("tp", "fp", "tn", "fn")] == [2, 8, 2, 4]
    assert report["test"]["coverage"] == 1


def test_metrics_keep_failures_and_null_denominators():
    observations = [
        Observation("tp.en", True, .95, duration_ms=1, input_tokens=3, output_tokens=0),
        Observation("fp.en", False, .95, duration_ms=2, input_tokens=4, output_tokens=0),
        Observation("error.en", False, None, reason="TIMEOUT", duration_ms=10),
    ]
    report = summarize(observations, .95)
    assert report["coverage"] == 2 / 3
    assert report["tp"] == report["fp"] == 1
    assert report["brier_score"] == ((.95 - 1) ** 2 + .95**2) / 2
    assert report["p50_ms"] == 2 and report["p95_ms"] == 10
    assert report["input_tokens"] == 7 and report["output_tokens"] == 0
    assert not report["usage_complete"]
    assert report["failures"] == {"TIMEOUT": 1}
    assert report["observations"][-1]["probability"] is None
    empty = summarize([], .95)
    for key in ("precision", "recall", "false_block_rate", "coverage", "brier_score", "p50_ms"):
        assert empty[key] is None


def test_threshold_uses_only_tuning_and_blocks_on_authentication_failure():
    cases, languages, _ = load_corpus()
    probabilities = [Observation("a", True, .95), Observation("b", False, .94)]
    assert tune_threshold(probabilities) == .95
    assert tune_threshold(probabilities[:1]) is None

    class Engine:
        def __init__(self):
            self.calls = []

        async def evaluate(self, checkpoint):
            self.calls.append(checkpoint.index)
            if checkpoint.index > 3:
                raise EngineError(AssessmentFailure.AUTH_ERROR)
            return Assessment(.9 if checkpoint.index < 3 else .1, "test-pinned", 10, 0)

    engine = Engine()
    report = asyncio.run(jev_report(engine, "test-pinned", cases, languages))
    assert report["threshold"] == .9
    assert engine.calls == [1, 2, 3, 4]
    assert report["tune"]["failures"] == {"AUTH_ERROR": 7}
    assert report["test"]["failures"] == {"AUTH_ERROR": 16}
    assert report["test"]["attempts"] == 0
    assert report["test"]["coverage"] == 0
