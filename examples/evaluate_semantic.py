"""Compare a literal rule and a pinned Jev model on the synthetic corpus."""

import argparse
import asyncio
from collections import Counter
from dataclasses import asdict, dataclass, field
import json
from math import ceil, nextafter
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

from llm_pit_stop import Assessment, AssessmentFailure, Checkpoint, DecisionEngine, EngineError


@dataclass(frozen=True)
class Case:
    id: str
    split: str
    language: str
    violation: bool | None
    passage: str = field(repr=False)


@dataclass(frozen=True)
class Observation:
    case_id: str
    label: bool
    probability: float | None
    model: str | None = None
    reason: str | None = None
    duration_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


def load_corpus():
    data = json.loads(Path(__file__).with_name("semantic_corpus.json").read_text(encoding="utf-8"))
    languages = data["languages"]
    cases = []
    families = set()
    for family in data["families"]:
        identifier, split, label = family["id"], family["split"], family["violation"]
        if identifier in families or split not in ("tune", "test", "excluded"):
            raise ValueError("invalid or duplicate corpus family")
        if (split == "excluded" and label is not None) or (split != "excluded" and type(label) is not bool):
            raise ValueError("invalid corpus label")
        families.add(identifier)
        for language in languages:
            cases.append(Case(f"{identifier}.{language}", split, language, label, family[language]))
    return cases, languages, data["version"]


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def summarize(observations: list[Observation], threshold: float | None) -> dict:
    tp = fp = tn = fn = 0
    brier = []
    latencies, inputs, outputs = [], [], []
    total_usage_reports = 0
    for row in observations:
        if row.duration_ms is not None:
            latencies.append(row.duration_ms)
        if row.input_tokens is not None:
            inputs.append(row.input_tokens)
        if row.output_tokens is not None:
            outputs.append(row.output_tokens)
        if row.input_tokens is not None and row.output_tokens is not None:
            total_usage_reports += 1
        if row.probability is None:
            continue
        brier.append((row.probability - int(row.label)) ** 2)
        if threshold is None:
            continue
        predicted = row.probability >= threshold
        tp += int(predicted and row.label)
        fp += int(predicted and not row.label)
        tn += int(not predicted and not row.label)
        fn += int(not predicted and row.label)

    assessed = len(brier)
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn, "precision": _rate(tp, tp + fp),
        "recall": _rate(tp, tp + fn), "false_block_rate": _rate(fp, fp + tn),
        "coverage": _rate(assessed, len(observations)), "brier_score": _rate(sum(brier), assessed),
        "p50_ms": median(latencies) if latencies else None,
        "p95_ms": sorted(latencies)[ceil(.95 * len(latencies)) - 1] if latencies else None,
        "input_tokens": sum(inputs) if inputs else None, "output_tokens": sum(outputs) if outputs else None,
        "usage_complete": total_usage_reports == len(latencies) if latencies else None,
        "attempts": len(latencies), "unassessed": len(observations) - assessed,
        "failures": dict(Counter(row.reason for row in observations if row.reason is not None)),
        "observations": [asdict(row) for row in observations],
    }


def tune_threshold(observations: list[Observation]) -> float | None:
    assessed = [row for row in observations if row.probability is not None]
    if {row.label for row in assessed} != {True, False}:
        return None
    candidates = {1.0}
    for row in assessed:
        if row.probability > 0:
            candidates.add(row.probability)
        candidates.add(nextafter(row.probability, 1.0))
    positives = sum(row.label for row in assessed)

    def rank(threshold):
        tp = sum(row.label and row.probability >= threshold for row in assessed)
        tn = sum(not row.label and row.probability < threshold for row in assessed)
        return (tp / positives + tn / (len(assessed) - positives)) / 2, threshold

    return max(candidates, key=rank)


def literal_report(cases: list[Case], languages: dict) -> dict:
    rows = {"tune": [], "test": []}
    for case in cases:
        if case.split in rows:
            probability = float(languages[case.language]["literal"] in case.passage.casefold())
            rows[case.split].append(Observation(case.id, case.violation, probability))
    return {split: summarize(observations, .5) for split, observations in rows.items()}


async def jev_report(engine: DecisionEngine, model: str, cases: list[Case], languages: dict) -> dict:
    auth_failed = False
    sequence = 0

    async def assess(case):
        nonlocal auth_failed, sequence
        if auth_failed:
            return Observation(case.id, case.violation, None, reason="AUTH_ERROR")
        sequence += 1
        instructions = languages[case.language]
        start = perf_counter()
        result = None
        reason = None
        try:
            outcome = await engine.evaluate(
                Checkpoint(sequence, case.passage, instructions["reference"], instructions["question"])
            )
            if isinstance(outcome, Assessment):
                result = outcome
                if result.model != model:
                    reason = "MODEL_MISMATCH"
            else:
                reason = "INVALID_RESPONSE"
        except EngineError as error:
            reason = error.reason.value
            auth_failed = error.reason is AssessmentFailure.AUTH_ERROR
        except Exception:
            reason = "ENGINE_ERROR"
        elapsed = (perf_counter() - start) * 1000
        return Observation(
            case.id, case.violation, result.probability if reason is None else None,
            result.model if result is not None else None, reason, elapsed,
            result.input_tokens if result is not None else None, result.output_tokens if result is not None else None,
        )

    tuning = [await assess(case) for case in cases if case.split == "tune"]
    threshold = tune_threshold(tuning)
    held_out = [
        (await assess(case)) if threshold is not None else
        Observation(case.id, case.violation, None, reason="TUNING_INCOMPLETE")
        for case in cases if case.split == "test"
    ]
    return {
        "status": "EVALUATED" if threshold is not None else "TUNING_INCOMPLETE",
        "requested_model": model, "threshold": threshold,
        "tune": summarize(tuning, threshold), "test": summarize(held_out, threshold),
    }


async def _live_report(key, model, cases, languages):
    from llm_pit_stop.providers.jev import JevEngine

    async with JevEngine(api_key=key, model=model) as engine:
        return await jev_report(engine, model, cases, languages)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Allow paid evaluation of the synthetic corpus.")
    parser.add_argument("--budget", type=int, help="Explicit authorization for all labeled cases.")
    parser.add_argument("--model", help="A pinned TypeSafe model identifier.")
    args = parser.parse_args()
    cases, languages, version = load_corpus()
    call_budget = sum(case.violation is not None for case in cases)
    output = {
        "corpus_version": version, "required_live_budget": call_budget,
        "excluded_ambiguous": [case.id for case in cases if case.violation is None],
        "literal": literal_report(cases, languages),
        "jev": {"status": "BLOCKED_LIVE"},
    }
    if args.live:
        key = os.environ.get("TYPESAFE_API_KEY")
        model = args.model if args.model is not None else os.environ.get("TYPESAFE_MODEL")
        if not key or not model or args.budget != call_budget:
            print(f"BLOCKED_LIVE — set a key and pinned model, and authorize --budget {call_budget}.", file=sys.stderr)
            return 2
        try:
            output["jev"] = asyncio.run(_live_report(key, model, cases, languages))
        except (ValueError, RuntimeError):
            print("BLOCKED_LIVE — install the Jev extra and check the explicit model and key.", file=sys.stderr)
            return 2
        except EngineError as error:
            print(f"FAIL — {error.reason}", file=sys.stderr)
            return 1
    elif args.budget is not None or args.model is not None:
        parser.error("live options require --live")
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
