"""Run the checkout-only deadline benchmark."""

import argparse
import asyncio
import csv
from datetime import date
from decimal import Decimal, InvalidOperation
from importlib.util import find_spec
import json
from math import isfinite
import os
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit
from uuid import uuid4

from .dataset import audit, audit_tuning_overlap, decode, load
from .experiment import THRESHOLD, measure, observation, offline
from .metrics import compare, grouped
from .records import append, canonical, create, finish, index, manifest, read_run, rows_from, table


_LABELS = {"A": "A · async iterator", "B": "B · literal", "C": "C · numeric",
           "D": "D · contextual", "E": "E · Jev"}
_SMOKE = "delivery-0-en-0"


class BlockedLive(ValueError):
    pass


def _threshold(value):
    number = float(value)
    if not 0 < number <= 1:
        raise argparse.ArgumentTypeError("thresholds must be in (0, 1]")
    return number


def _report(metrics, note):
    return table({_LABELS[method]: item["all"] for method, item in metrics.items()}, note)


def _offline(args, cases, sha):
    data = manifest("offline", sha)
    create(args.out, data)
    observations = asyncio.run(offline(cases))
    indexed = index(cases, observations, "ABCD")
    metrics = {method: grouped(cases, rows, THRESHOLD) for method, rows in indexed.items()}
    finish(args.out, data | {"state": "LOCAL_COMPLETE"}, observations, metrics, _report(
        metrics, "Local rules on the frozen synthetic regression corpus. A has no classification. "
        "Latency starts when a case is yielded. API cost is zero for these arms.",
    ))


def _compare(args, cases, sha):
    local_data, local_rows = read_run(args.local, sha)
    jev_data, jev_rows = read_run(args.jev, sha)
    if local_data["kind"] != "offline" or jev_data["kind"] != "live" or jev_data["configuration"]["smoke"]:
        raise ValueError("compare requires a local run and a full-corpus Jev run")
    local = index(cases, local_rows, "ABCD")
    jev = index(cases, jev_rows, "E")["E"]
    tariff = jev_data["tariff"]
    metrics = {method: grouped(cases, rows, THRESHOLD) for method, rows in local.items()}
    metrics["E"] = grouped(cases, jev, THRESHOLD, tariff)
    comparisons, csv_rows = {}, []
    for method in "BCD":
        comparisons[method], paired = compare(cases, local[method], jev, THRESHOLD)
        csv_rows.extend({"method": method, **row} for row in paired)
    complete = (jev_data["state"] == "LIVE_COMPLETE" and metrics["E"]["all"]["coverage"] == 1
                and metrics["E"]["all"]["cost_complete"])
    state = "PASS_FULL" if complete else "INCOMPLETE"
    data = manifest("compare", sha, artifacts={
        "local_observations_sha256": local_data["observations_sha256"],
        "jev_observations_sha256": jev_data["observations_sha256"],
    }, state=state, requested_model=jev_data["requested_model"], effective_model=jev_data["effective_model"],
        tariff=tariff)
    create(args.out, data)
    with (args.out / "paired.csv").open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=("method", "id", "label", "local", "jev", "change"))
        writer.writeheader()
        writer.writerows(csv_rows)
    note = (
        f"{state}. Individual metrics and matched-ID comparisons at the frozen threshold of 0.95. "
        "Observations include failed and unattempted cases. See metrics.json for each family and paired change examples."
    )
    finish(args.out, data, local_rows + jev_rows, {"individual": metrics, "paired": comparisons},
           _report(metrics, note))


def _replay(args, cases, sha):
    original, rows = read_run(args.run, sha)
    if original["kind"] != "live":
        raise ValueError("replay requires saved Jev observations")
    if original["configuration"]["smoke"]:
        cases = [case for case in cases if case.id == _SMOKE]
    jev = index(cases, rows, "E")["E"]
    tariff = original["tariff"]
    thresholds = list(dict.fromkeys(args.thresholds))
    metrics = {str(threshold): grouped(cases, jev, threshold, tariff) for threshold in thresholds}
    out = args.out or args.run.with_name(f"{args.run.name}-replay-{uuid4().hex[:8]}")
    data = manifest("replay", sha, config={"thresholds": thresholds, "primary_threshold": THRESHOLD},
                    artifacts={"jev_observations_sha256": original["observations_sha256"]},
                    requested_model=original["requested_model"], effective_model=original["effective_model"],
                    tariff=tariff, state=original["state"])
    note = ("Recomputed from existing Jev probabilities. Threshold 0.95 is the frozen primary setting. "
            "Other thresholds are exploratory on this corpus. Each row reuses the same attempts and costs.")
    create(out, data)
    finish(out, data, rows, metrics,
           table({f"E · Jev at {threshold}": item["all"] for threshold, item in metrics.items()}, note))
    print(out)


def _tariff(args):
    parsed = urlsplit(args.rate_source or "")
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or parsed.query:
        raise BlockedLive("provide the plain HTTPS pricing source via --rate-source")
    try:
        checked_date = date.fromisoformat(args.rate_date or "").isoformat()
        prices = [Decimal(value) for value in (args.usd_in, args.usd_out)]
        if any(not value.is_finite() or value < 0 or not isfinite(float(value)) for value in prices):
            raise ValueError
    except (InvalidOperation, TypeError, ValueError):
        raise BlockedLive("provide nonnegative USD rates and an ISO date via --rate-date") from None
    return {"currency": "USD", "usd_in": str(prices[0]), "usd_out": str(prices[1]),
            "date_utc": checked_date, "source": args.rate_source}


def _resume(path, data, cases):
    old = decode((path / "manifest.json").read_bytes())
    for key in ("schema", "sha256", "git_sha", "runtime_tree", "protocol_sha256", "configuration",
                "requested_model", "tariff"):
        if canonical(data[key]) != canonical(old[key]):
            raise ValueError(f"resume requires identical {key}")
    ids = {case.id for case in cases}
    attempted_path = path / "attempts.jsonl"
    attempts = [row["id"] for row in rows_from(attempted_path.read_bytes())] if attempted_path.exists() else []
    if len(set(attempts)) != len(attempts) or not set(attempts) <= ids:
        raise ValueError("invalid attempt journal")
    progress = path / "progress.jsonl"
    observed = rows_from(progress.read_bytes()) if progress.exists() else []
    by_id = {row["id"]: row for row in observed}
    if len(by_id) != len(observed) or not by_id.keys() <= set(attempts):
        raise ValueError("invalid completed observations")
    for identifier in attempts:
        if identifier not in by_id:
            by_id[identifier] = observation("E", identifier, "UNCERTAIN", "UNCERTAIN_BILLING") | {"attempted": True}
    padded = [by_id.get(case.id, observation("E", case.id, "NOT_ATTEMPTED", "NOT_ATTEMPTED")) for case in cases]
    index(cases, padded, "E")
    return attempts, by_id


async def _execute_paid(path, engine, cases, tariff, budget, already, observations):
    used = 0
    for case in cases:
        if case.id in already:
            continue
        if used == budget:
            break
        base = await measure("A", case)
        append(path / "attempts.jsonl", {"id": case.id})
        used += 1
        try:
            row = await measure("E", case, engine=engine, tariff=tariff, first_connection=used == 1)
        except Exception:
            row = observation("E", case.id, "UNCERTAIN", "UNCERTAIN_BILLING") | {"attempted": True}
        else:
            row["extra_unit_ms"] = row["unit_ms"] - base["unit_ms"]
        append(path / "progress.jsonl", row)
        observations[case.id] = row
        if row["status"] != "VALID":
            break
    return used


def _live(args, cases, sha):
    if not args.authorize_spend or not args.model or not re.fullmatch(r"jev-[0-9]+\.[0-9]+\.[0-9]+(?:[-.][a-z0-9.-]+)?", args.model):
        raise BlockedLive("provide a pinned Jev model and explicitly authorize this run with --authorize-spend")
    key = os.environ.get("TYPESAFE_API_KEY")
    if not key or find_spec("httpx") is None:
        raise BlockedLive('configure TYPESAFE_API_KEY privately and install ".[jev]"')
    tariff = _tariff(args)
    if args.smoke:
        if args.resume is not None:
            raise ValueError("smoke requires its own one-call run")
        cases = [case for case in cases if case.id == _SMOKE]
    from llm_pit_stop import EngineError
    from llm_pit_stop.providers.jev import JevEngine

    try:
        engine = JevEngine(api_key=key, model=args.model, timeout_ms=3000)
    except ValueError:
        raise BlockedLive("the private API key or model configuration is invalid") from None
    data = manifest("live", sha, config={"smoke": args.smoke, "threshold": THRESHOLD,
                                        "checkpoint": "line", "timeout_ms": 3000, "max_checks": 1,
                                        "action": "PAUSE", "mode": "shadow"},
                    requested_model=args.model, tariff=tariff, state="INCOMPLETE",
                    attempts_authorized=args.budget)
    already, observations = _resume(args.resume, data, cases) if args.resume is not None else ([], {})
    remaining = len(cases) - len(already)
    if (args.budget is None or not 0 < args.budget <= remaining
            or (args.resume is None and args.budget != remaining)):
        raise BlockedLive(f"authorize a fresh request budget for this run ({remaining} unattempted IDs)")
    create(args.out, data)
    for identifier in already:
        append(args.out / "attempts.jsonl", {"id": identifier})
        append(args.out / "progress.jsonl", observations[identifier])

    async def execute():
        used = 0
        try:
            async with engine:
                used = await _execute_paid(args.out, engine, cases, tariff, args.budget, set(already), observations)
        except EngineError as failure:
            return used, failure.reason.value
        return used, None

    used, engine_failure = asyncio.run(execute())
    rows = [observations.get(case.id, observation("E", case.id, "NOT_ATTEMPTED", "NOT_ATTEMPTED")) for case in cases]
    by_id = index(cases, rows, "E")["E"]
    metrics = {"E": grouped(cases, by_id, THRESHOLD, tariff)}
    full = metrics["E"]["all"]
    models = sorted({row["model"] for row in rows if row["model"] is not None})
    complete = full["coverage"] == 1 and full["cost_complete"] and engine_failure is None
    state = "PASS_SMOKE" if args.smoke and complete else ("LIVE_COMPLETE" if complete else "INCOMPLETE")
    data.update(effective_model=models[0] if len(models) == 1 else models or None,
                attempts_made=len(already) + used, attempts_this_run=used, state=state,
                engine_failure=engine_failure)
    finish(args.out, data, rows, metrics, _report(
        metrics, f"{state}. Sequential Jev calls with one assessment per ID. "
        "Unit latency is paired with an immediately preceding iterator read. Estimated charges use reported usage.",
    ))
    return 0 if complete else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("validate", help="Verify the frozen corpus and generate a stratified audit.")
    local = commands.add_parser("offline", help="Run the four local arms.")
    local.add_argument("--out", type=Path, required=True)
    paired = commands.add_parser("compare", help="Compare saved local and Jev runs on matching IDs.")
    paired.add_argument("--local", type=Path, required=True)
    paired.add_argument("--jev", type=Path, required=True)
    paired.add_argument("--out", type=Path, required=True)
    replay = commands.add_parser("replay", help="Recalculate thresholds offline.")
    replay.add_argument("--run", type=Path, required=True)
    replay.add_argument("--thresholds", nargs="+", type=_threshold, required=True)
    replay.add_argument("--out", type=Path)
    live = commands.add_parser("live", help="Run an explicitly authorized paid Jev experiment.")
    live.add_argument("--smoke", action="store_true")
    live.add_argument("--authorize-spend", action="store_true")
    live.add_argument("--model")
    live.add_argument("--budget", type=int)
    live.add_argument("--usd-in")
    live.add_argument("--usd-out")
    live.add_argument("--rate-date", default=os.environ.get("BENCHMARK_RATE_DATE"))
    live.add_argument("--rate-source", default=os.environ.get("BENCHMARK_RATE_SOURCE"))
    live.add_argument("--out", type=Path, required=True)
    live.add_argument("--resume", type=Path)
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] in ("prepare", "perf"):
        from .performance import main as performance

        return performance(argv)
    commands.add_parser("prepare", help="Install explicit baseline and candidate wheels outside the checkout.")
    commands.add_parser("perf", help="Measure prepared environments without network access.")
    args = parser.parse_args(argv)
    try:
        cases, sha = load()
        match args.command:
            case "validate":
                print(json.dumps({"sha256": sha, **audit(cases), "tuning_overlap": audit_tuning_overlap(cases)}, indent=2))
            case "offline":
                _offline(args, cases, sha)
            case "compare":
                _compare(args, cases, sha)
            case "replay":
                _replay(args, cases, sha)
            case "live":
                return _live(args, cases, sha)
    except BlockedLive as error:
        print(f"BLOCKED_LIVE — {error}", file=sys.stderr)
        return 2
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        print(f"FAIL — {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
