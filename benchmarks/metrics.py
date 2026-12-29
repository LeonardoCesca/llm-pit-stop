"""Deterministic scoring, billing and paired comparisons of recorded cases."""

from collections import Counter
from decimal import Decimal
from math import ceil


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def nearest(values, fraction):
    ordered = sorted(values)
    return ordered[ceil(fraction * len(ordered)) - 1] if ordered else None


def classify(decisions, *, eligible):
    counts = [0, 0, 0, 0]
    for label, decision in decisions:
        counts[2 * label + int(decision)] += 1
    tn, fp, fn, tp = counts
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": rate(tp, tp + fp), "recall": rate(tp, tp + fn),
        "f1": rate(2 * tp, 2 * tp + fp + fn),
        "false_block_rate": rate(fp, fp + tn), "coverage": rate(sum(counts), eligible),
        "valid": sum(counts), "n": eligible,
    }


def known_cost(row, tariff):
    return (
        (row["input_tokens"] or 0) * Decimal(tariff["usd_in"])
        + (row["output_tokens"] or 0) * Decimal(tariff["usd_out"])
    ) / 1_000_000


def billing(rows, tariff, tp=None):
    if tariff is None:
        return {"known_usd": 0, "cost_complete": True, "usd_per_1000": 0, "usd_per_tp": 0 if tp else None}
    attempted = [row for row in rows if row["attempted"]]
    known = sum(known_cost(row, tariff) for row in attempted)
    complete = bool(attempted) and all(
        row["input_tokens"] is not None and row["output_tokens"] is not None for row in attempted
    )
    return {
        "known_usd": float(known), "cost_complete": complete,
        "usd_per_1000": float(known * 1000 / len(attempted)) if complete else None,
        "usd_per_tp": float(known / tp) if complete and tp else None,
        "input_tokens_known": sum(row["input_tokens"] or 0 for row in attempted),
        "output_tokens_known": sum(row["output_tokens"] or 0 for row in attempted),
        "attempts_with_usage": sum(row["input_tokens"] is not None and row["output_tokens"] is not None
                                   for row in attempted),
    }


def prediction(row, threshold):
    if row["status"] != "VALID":
        return None
    if row["method"] == "E":
        return row["score"] >= threshold
    return row["recommended"] in ("PAUSE", "CANCEL")


def summarize(cases, rows, threshold, tariff=None):
    paired = [(case, rows[case.id]) for case in cases]
    values = [(case, row, prediction(row, threshold)) for case, row in paired]
    counts = classify(((c.label, d) for c, _, d in values if d is not None), eligible=len(cases))
    if paired and paired[0][1]["method"] == "A":
        counts = {key: None for key in counts} | {"n": len(cases)}
    durations = [row["unit_ms"] for _, row in paired if row["unit_ms"] is not None]
    attempted = [row for _, row in paired if row["attempted"]]
    valid_evaluator = [row["evaluator_ms"] for _, row, decision in values
                       if decision is not None and row["attempted"] and row["evaluator_ms"] is not None]
    attempts_ms = [row["evaluator_ms"] for row in attempted if row["evaluator_ms"] is not None]
    brier = [(row["score"] - case.label) ** 2 for case, row, decision in values
             if row["method"] == "E" and decision is not None]
    latencies = [row["extra_unit_ms"] for _, row in paired if row["extra_unit_ms"] is not None]
    first_connection = next((row["evaluator_ms"] for row in attempted if row["first_connection"]), None)
    following = [row["evaluator_ms"] for row in attempted
                 if not row["first_connection"] and row["evaluator_ms"] is not None]
    return counts | billing([row for _, row in paired], tariff, counts["tp"]) | {
        "brier_score": rate(sum(brier), len(brier)), "p50_ms": nearest(durations, .5),
        "p95_ms": nearest(durations, .95), "evaluator_p95_attempt_ms": nearest(attempts_ms, .95),
        "evaluator_p95_valid_ms": nearest(valid_evaluator, .95),
        "evaluator_latency_samples": len(attempts_ms), "valid_evaluator_latency_samples": len(valid_evaluator),
        "first_connection_ms": first_connection, "following_attempt_p95_ms": nearest(following, .95),
        "following_attempt_samples": len(following), "extra_p50_ms": nearest(latencies, .5),
        "extra_p95_ms": nearest(latencies, .95), "paired_latency_samples": len(latencies),
        "attempted": len(attempted), "statuses": dict(Counter(row["status"] for _, row in paired)),
        "failures": dict(Counter(row["reason"] for _, row in paired if row["status"] in ("ERROR", "UNCERTAIN"))),
    }


def grouped(cases, rows, threshold, tariff=None):
    return {"all": summarize(cases, rows, threshold, tariff)} | {
        dimension: {
            value: summarize([case for case in cases if getattr(case, dimension) == value], rows, threshold, tariff)
            for value in sorted({getattr(case, dimension) for case in cases})
        }
        for dimension in ("lang", "domain", "family")
    }


def compare(cases, local, jev, threshold):
    rows = []
    for case in cases:
        before = prediction(local[case.id], threshold)
        after = prediction(jev[case.id], threshold)
        if before is None or after is None:
            category = "unpaired"
        elif before == after:
            category = "same"
        elif case.label:
            category = "fixed_fn" if after else "introduced_fn"
        else:
            category = "introduced_fp" if after else "fixed_fp"
        rows.append({"id": case.id, "label": case.label, "local": before, "jev": after, "change": category})

    def pair_metrics(items):
        valid = [row for row in items if row["change"] != "unpaired"]
        changes = Counter(row["change"] for row in valid)
        return {
            "eligible": len(items), "paired": len(valid), "coverage": rate(len(valid), len(items)),
            "local": classify(((row["label"], row["local"]) for row in valid), eligible=len(valid)),
            "jev": classify(((row["label"], row["jev"]) for row in valid), eligible=len(valid)),
            "changes": {key: changes[key] for key in ("fixed_fp", "introduced_fp", "fixed_fn", "introduced_fn")},
        }

    report = {"all": pair_metrics(rows)}
    for dimension in ("lang", "domain", "family"):
        groups = {}
        for case, row in zip(cases, rows, strict=True):
            groups.setdefault(getattr(case, dimension), []).append(row)
        report[dimension] = {key: pair_metrics(value) for key, value in sorted(groups.items())}
    report["examples"] = {
        change: [row["id"] for row in rows if row["change"] == change][:5]
        for change in report["all"]["changes"]
    }
    return report, rows
