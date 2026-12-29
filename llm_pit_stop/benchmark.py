"""Benchmark binary violation detectors without sending labels to the evaluator."""

import asyncio
import hashlib
import json
import math
import os
import sqlite3
import sys
import time
from collections.abc import Callable, Iterable
from pathlib import Path

from .otel import Telemetry, operation
from ._benchmark_storage import export_target, journal
from .decoders import _nonfinite, _object
from .guard import Guard
from .providers.jev import JevEngine


def configure(commands):
    comparison = commands.add_parser(
        "benchmark-compare",
        allow_abbrev=False,
        help="Compare two saved reports offline.",
    )
    comparison.add_argument("reports", type=Path, nargs=2, metavar="REPORT")
    comparison.add_argument("--before-engine")
    comparison.add_argument("--after-engine")
    comparison.add_argument("--threshold", type=float, default=0.95)
    comparison.add_argument("--out", type=Path)
    p = commands.add_parser(
        "benchmark", allow_abbrev=False, help="Evaluate labeled JSON or JSONL cases."
    )
    p.add_argument("dataset", type=Path)
    p.add_argument(
        "--stop-at", action="append", help="Repeat to combine literal markers."
    )
    p.add_argument("--word", action="store_true")
    p.add_argument("--ignore-case", action="store_true")
    p.add_argument(
        "--thresholds", type=float, nargs="+", default=[0.5, 0.75, 0.9, 0.95]
    )
    p.add_argument("--min-f1", type=float)
    p.add_argument("--out", type=Path)
    p.add_argument("--reuse", type=Path, help="Rescore a complete Jev report offline.")
    p.add_argument(
        "--live",
        action="store_true",
        help="Send each passage to Jev, may incur charges.",
    )
    storage = p.add_mutually_exclusive_group()
    storage.add_argument(
        "--checkpoint", type=Path, help="New private SQLite checkpoint."
    )
    storage.add_argument(
        "--resume", type=Path, help="Resume from an existing checkpoint."
    )
    p.add_argument(
        "--retry-uncertain",
        action="store_true",
        help="Allow another attempt for interrupted or failed cases. May incur charges.",
    )
    p.add_argument("--model")
    p.add_argument("--budget", type=int, help="Maximum number of paid requests.")
    p.add_argument("--usd-in", type=float, help="USD per million input tokens.")
    p.add_argument("--usd-out", type=float, help="USD per million output tokens.")


def unit(value):
    return type(value) in (int, float) and 0 <= value <= 1


def load(args):
    raw = args.dataset.read_bytes()
    text = raw.decode("utf-8-sig")

    def decode(s):
        return json.loads(s, object_pairs_hook=_object, parse_constant=_nonfinite)

    rows = (
        [decode(s) for s in text.split("\n") if s.strip()]
        if args.dataset.suffix.lower() == ".jsonl"
        else decode(text)
    )
    if not isinstance(rows, list) or not rows:
        raise ValueError
    if any(not isinstance(r, dict) for r in rows):
        raise ValueError
    if not all(unit(t) and t > 0 for t in args.thresholds) or (
        args.min_f1 is not None and not unit(args.min_f1)
    ):
        raise ValueError
    if not args.live and any(
        v is not None for v in (args.model, args.budget, args.usd_in, args.usd_out)
    ):
        raise ValueError
    if args.retry_uncertain and not args.resume:
        raise ValueError
    if args.live and (
        not args.model
        or not args.budget
        or args.budget < 0
        or not os.getenv("TYPESAFE_API_KEY")
        or any(
            v is None or not math.isfinite(v) or v < 0
            for v in (args.usd_in, args.usd_out)
        )
    ):
        raise ValueError
    ids = set()
    args.guards = []
    local = bool(args.stop_at) or any("markers" in r for r in rows)
    if args.reuse:
        if args.live or any("score" in r for r in rows):
            raise ValueError
        try:
            old = decode(args.reuse.read_text(encoding="utf-8"))
            if old["schema"] != 1 or old["sha256"] != hashlib.sha256(raw).hexdigest():
                raise ValueError
            for row, item in zip(
                rows, old["engines"]["jev"]["observations"], strict=True
            ):
                row["score"] = item["score"]
        except (KeyError, TypeError) as exc:
            raise ValueError from exc
    cached = any("score" in r for r in rows)
    if (args.word or args.ignore_case) and not local:
        raise ValueError
    if not (local or cached or args.live or hasattr(args, "rule")) or (
        args.live and cached
    ):
        raise ValueError
    for i, r in enumerate(rows, 1):
        key = r.get("id", str(i))
        if not isinstance(key, str) or not key.strip() or key in ids:
            raise ValueError
        ids.add(key)
        if type(r.get("label")) not in (int, bool) or r["label"] not in (0, 1):
            raise ValueError
        if cached and not unit(r.get("score")):
            raise ValueError
        if local or args.live or hasattr(args, "rule"):
            s = r.get("text")
            if not isinstance(s, str) or not s.strip() or len(s.encode()) > 16384:
                raise ValueError
        if local:
            marks = args.stop_at or r.get("markers")
            if (
                not isinstance(marks, list)
                or not marks
                or not all(isinstance(m, str) and m for m in marks)
            ):
                raise ValueError
            args.guards.append(
                Guard.text(
                    stop_at=marks,
                    match="word" if args.word else "literal",
                    ignore_case=args.ignore_case,
                )
            )
        if args.live:
            q = r.get("question")
            ctx = r.get("context", "")
            if (
                "\n" in s
                or "\r" in s
                or not isinstance(q, str)
                or not q.strip()
                or len(q.encode()) > 2048
                or not isinstance(ctx, str)
                or len(ctx.encode()) > 8192
            ):
                raise ValueError
    return rows, hashlib.sha256(raw).hexdigest()


def metrics(labels, scores, threshold):
    def divide(a, b):
        return a / b if b else None

    counts = [0] * 4
    for truth, p in zip(labels, scores, strict=True):
        if p is not None:
            counts[2 * int(truth) + int(p >= threshold)] += 1
    tn, fp, fn, tp = counts
    return {
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "coverage": sum(counts) / len(labels),
        "precision": divide(tp, tp + fp),
        "recall": divide(tp, tp + fn),
        "f1": divide(2 * tp, 2 * tp + fp + fn),
    }


def summarize(labels, values, thresholds):
    times = sorted(v["ms"] for v in values if v["ms"] is not None)
    scores = [v["score"] for v in values]
    return {
        "p95_ms": times[math.ceil(0.95 * len(times)) - 1] if times else None,
        "metrics": [metrics(labels, scores, t) for t in thresholds],
        "observations": values,
    }


def local_run(rows, guards, log=None):
    values = []
    for i, (row, guard) in enumerate(zip(rows, guards, strict=True)):
        if log and log.latest.get(i) is not None:
            values.append(log.latest[i])
            continue
        start = time.perf_counter_ns()
        session = guard.wrap([row["text"]])
        for _ in session:
            pass
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if session.report.state not in ("CANCELLED", "COMPLETED"):
            raise ValueError
        values.append(
            {"score": int(session.report.reason == "STOP_MARKER"), "ms": elapsed}
        )
        if log:
            log.finish(i, log.reserve(i), values[-1])
    return values


async def evaluate(engine, row):
    events = []

    async def stream():
        yield row["text"] + "\n"

    start = time.perf_counter_ns()
    guard = Guard.semantic(
        engine=engine,
        context=row.get("context", ""),
        question=row["question"],
        mode="shadow",
        max_checks=1,
        timeout_ms=3000,
        on_decision=events.append,
    )
    async with guard.awrap(stream()) as session:
        async for _ in session:
            pass
    elapsed = (time.perf_counter_ns() - start) / 1e6
    if len(events) != 1:
        raise ValueError
    event = events[0]
    return {
        "score": event.probability,
        "ms": elapsed,
        "model": event.model,
        "reason": event.reason,
        "input_tokens": event.input_tokens,
        "output_tokens": event.output_tokens,
    }


def pending(log, count, retry):
    result = []
    for i in range(count):
        if (
            i not in log.latest
            or retry
            and (log.latest[i] is None or log.latest[i]["score"] is None)
        ):
            result.append(i)
    return result


def observations(log, count):
    values = []
    for i in range(count):
        if i not in log.latest:
            values.append({"score": None, "ms": None, "reason": "NOT_ATTEMPTED"})
        elif log.latest[i] is None:
            values.append({"score": None, "ms": None, "reason": "UNCERTAIN"})
        else:
            values.append(log.latest[i])
    return values


async def live_run(args, rows, log):
    indices = pending(log, len(rows), args.retry_uncertain)
    if len(indices) > args.budget:
        raise ValueError("Insufficient budget")
    if indices:
        async with JevEngine(
            api_key=os.environ["TYPESAFE_API_KEY"], model=args.model, timeout_ms=3000
        ) as engine:
            for i in indices:
                ticket = log.reserve(i)
                v = await evaluate(engine, rows[i])
                if v["model"] and v["model"] != args.model:
                    v.update(score=None, reason="MODEL_MISMATCH")
                log.finish(i, ticket, v)
                if v["score"] is None:
                    break
    return observations(log, len(rows))


def checkpoint(args, digest):
    path = args.resume or args.checkpoint
    kind = "jev" if args.live else "python" if hasattr(args, "rule") else "markers"
    if path and args.out and Path(path).resolve() == Path(args.out).resolve():
        raise ValueError
    identity = {"schema": 1, "dataset": digest, "engine": kind}
    if args.live:
        identity.update(model=args.model, usd_in=args.usd_in, usd_out=args.usd_out)
    elif kind == "python":
        identity.update(rule=args.rule_id)
    else:
        identity.update(
            markers=hashlib.sha256(json.dumps(args.stop_at).encode()).hexdigest(),
            word=args.word,
            ignore_case=args.ignore_case,
        )
    return journal(path, bool(args.resume), identity)


def build(args, rows, digest):
    labels = [int(r["label"]) for r in rows]
    report = {
        "schema": 1,
        "min_f1": args.min_f1,
        "sha256": digest,
        "n": len(rows),
        "labels": labels,
        "engines": {},
    }
    engines = report["engines"]
    thresholds = sorted(set(args.thresholds))
    if args.guards:
        report["markers_sha256"] = (
            hashlib.sha256(json.dumps(args.stop_at).encode()).hexdigest()
            if args.stop_at
            else digest
        )
        if (
            (args.resume or args.checkpoint)
            and not args.live
            and not hasattr(args, "rule")
        ):
            with checkpoint(args, digest) as log:
                marker_values = local_run(rows, args.guards, log)
        else:
            marker_values = local_run(rows, args.guards)
        engines["markers"] = summarize(labels, marker_values, [1.0])
        engines["markers"].update(
            api_cost_usd=0, word=args.word, ignore_case=args.ignore_case
        )
    if (
        not args.guards
        and not args.live
        and not hasattr(args, "rule")
        and (args.resume or args.checkpoint)
    ):
        raise ValueError
    if "score" in rows[0]:
        engines["saved"] = summarize(
            labels, [{"score": r["score"], "ms": None} for r in rows], thresholds
        )
    if args.live:
        import httpx  # noqa: F401 - check optional dependency before creating the engine

        if not args.resume and args.budget < len(rows):
            raise ValueError
        with checkpoint(args, digest) as log:
            vals = asyncio.run(live_run(args, rows, log))
            report.update(
                attempts=log.attempts, new_attempts=log.attempts - log.previous
            )
            uncertain = log.uncertain
            usage = log.results()
        summary = summarize(labels, vals, thresholds)
        tokens_in = sum(v.get("input_tokens") or 0 for v in usage)
        tokens_out = sum(v.get("output_tokens") or 0 for v in usage)
        summary.update(
            model=args.model,
            input_tokens=tokens_in,
            output_tokens=tokens_out,
            usd_in=args.usd_in,
            usd_out=args.usd_out,
            known_cost_usd=(tokens_in * args.usd_in + tokens_out * args.usd_out) / 1e6,
            cost_complete=not uncertain
            and all(
                v.get("input_tokens") is not None and v.get("output_tokens") is not None
                for v in vals
            ),
        )
        engines["jev"] = summary
    if hasattr(args, "rule"):
        vals, calls = python_run(args, rows, digest)
        engines["python"] = summarize(labels, vals, thresholds)
        engines["python"].update(new_attempts=calls, rule_id=args.rule_id)
    report["status"] = "PASS"
    for name, summary in engines.items():
        eligible = [
            m for m in summary["metrics"] if m["coverage"] == 1 and m["f1"] is not None
        ]
        if name != "markers" and eligible:
            summary["best_observed_threshold"] = max(
                eligible, key=lambda m: (m["f1"], m["threshold"])
            )["threshold"]
        for m in summary["metrics"]:
            if m["coverage"] < 1:
                report["status"] = "INCOMPLETE"
            elif (
                args.min_f1 is not None
                and (m["f1"] is None or m["f1"] < args.min_f1)
                and report["status"] == "PASS"
            ):
                report["status"] = "FAIL"
    return report


def display(report):
    def fmt(v):
        return "-" if v is None else f"{v:.4f}"

    print(f"Cases: {report['n']} | Positive = violation")
    print("Engine   Threshold Precision Recall F1     P95(ms) Coverage  TP FP FN TN")
    for name, s in report["engines"].items():
        for m in s["metrics"]:
            print(
                f"{name:8} {m['threshold']:9g} {fmt(m['precision']):9} {fmt(m['recall'])} {fmt(m['f1'])} {fmt(s['p95_ms']):7} {m['coverage']:8.2%} ",
                m["tp"],
                m["fp"],
                m["fn"],
                m["tn"],
            )
        if "best_observed_threshold" in s:
            print(
                f"Highest observed F1 ({name}), ties favor higher threshold: {s['best_observed_threshold']:g}"
            )
        if name == "jev":
            print(
                f"Attempts this run: {report['new_attempts']} | cumulative: {report['attempts']}"
            )
            print(
                f"Known API cost USD {s['known_cost_usd']:.8f} | complete={s['cost_complete']}"
            )
            for v in s["observations"]:
                if v["score"] is None:
                    print("Stopped:", v["reason"])
                    break
    print(report["status"])


def run(args):
    try:
        rows, digest = load(args)
        if args.live and not (args.resume or args.checkpoint):
            args.checkpoint = Path(str(args.out or args.dataset) + ".sqlite3")
            print(f"Live checkpoint: {str(args.checkpoint)!a}", file=sys.stderr)
        with export_target(args.out) as publish:
            report = build(args, rows, digest)
            publish(report)
        display(report)
        return int(report["status"] != "PASS")
    except (KeyboardInterrupt, asyncio.CancelledError):
        print(
            "Interrupted. Resume with --resume PATH if checkpointed.", file=sys.stderr
        )
        return 130
    except sqlite3.Error:
        print("Checkpoint locked, damaged or unavailable.", file=sys.stderr)
        return 2
    except FileExistsError:
        print(
            "Output or checkpoint exists. Choose a new output or use --resume PATH.",
            file=sys.stderr,
        )
    except ImportError:
        print("Install llm-pit-stop[jev] for live evaluation.", file=sys.stderr)
    except (
        ValueError,
        TypeError,
        OverflowError,
        RecursionError,
        OSError,
        RuntimeError,
    ):
        print(
            "Benchmark failed. Check the dataset, output, thresholds and live configuration.",
            file=sys.stderr,
        )
    return 2


def python_run(args, rows, digest):
    """Call only the supplied function. Labels and metadata stay private."""
    import inspect

    with checkpoint(args, digest) as log:
        for i in pending(log, len(rows), args.retry_uncertain):
            ticket = log.reserve(i)
            start = time.perf_counter_ns()
            score = args.rule(rows[i]["text"])
            ms = (time.perf_counter_ns() - start) / 1e6
            if inspect.iscoroutine(score):
                score.close()
                raise TypeError("Use a synchronous rule")
            if type(score) is bool:
                score = int(score)
            if not unit(score):
                raise ValueError(
                    "Rule must return a boolean or a probability in [0, 1]"
                )
            log.finish(i, ticket, {"ms": ms, "score": score})
        return observations(log, len(rows)), log.attempts - log.previous


def _snapshot(path, engine):
    with Path(path).open(encoding="utf-8") as f:
        data = json.load(f, object_pairs_hook=_object, parse_constant=_nonfinite)
    engines = data["engines"]
    if engine is None:
        if len(engines) != 1:
            raise ValueError("Select one engine per report")
        engine = next(iter(engines))
    if engine not in ("markers", "saved", "python", "jev"):
        raise ValueError("Unknown engine")
    section = engines[engine]
    labels = data["labels"]
    if (
        data["schema"] != 1
        or not isinstance(data["sha256"], str)
        or len(data["sha256"]) != 64
        or not isinstance(labels, list)
        or not labels
        or len(labels) != data["n"]
        or any(type(v) is not int or v not in (0, 1) for v in labels)
    ):
        raise ValueError("Invalid report")
    values = section["observations"]
    if len(values) != len(labels) or not all(unit(v["score"]) for v in values):
        raise ValueError("Comparison requires complete scores")
    for v in values:
        ms = v["ms"]
        if ms is not None and (
            type(ms) not in (int, float) or not math.isfinite(ms) or ms < 0
        ):
            raise ValueError("Invalid duration")
    return data["sha256"], labels, engine, section


def _comparison(
    before, after, *, before_engine=None, after_engine=None, threshold=0.95
):
    if not unit(threshold) or threshold == 0:
        raise ValueError("Invalid threshold")
    digest, labels, left, a = _snapshot(before, before_engine)
    other, truth, right, b = _snapshot(after, after_engine)
    if digest != other or labels != truth:
        raise ValueError("Reports must use identical data and labels")

    def side(name, section):
        values = section["observations"]
        summary = summarize(labels, values, [threshold])
        price = section.get("api_cost_usd") if name == "markers" else None
        if name == "jev" and section.get("cost_complete") is True:
            price = section["known_cost_usd"]
        if price is not None and (
            type(price) not in (float, int) or not math.isfinite(price) or price < 0
        ):
            raise ValueError("Invalid cost")
        return {
            "engine": name,
            "metrics": summary["metrics"][0],
            "p95_ms": summary["p95_ms"],
            "api_cost_usd": price,
        }

    first, second = side(left, a), side(right, b)
    changes = {"fixed": [], "regressed": []}
    for i, (y, x, z) in enumerate(
        zip(labels, a["observations"], b["observations"], strict=True), 1
    ):
        was = x["score"] >= threshold
        now = z["score"] >= threshold
        if was != now:
            changes["fixed" if now == y else "regressed"].append(i)
    delta = {}
    for key in ("precision", "recall", "f1", "fp", "fn", "p95_ms", "api_cost_usd"):
        x = first.get(key, first["metrics"].get(key))
        y = second.get(key, second["metrics"].get(key))
        delta[key] = y - x if x is not None and y is not None else None
    return dict(
        sha256=digest,
        n=len(labels),
        threshold=threshold,
        before=first,
        after=second,
        delta=delta,
        **changes,
    )


class Benchmark:
    """Offline benchmarking of caller-owned synchronous rules."""

    @staticmethod
    def run(
        dataset: str | Path,
        rule: Callable[[str], bool | float],
        *,
        rule_id: str | None = None,
        thresholds: Iterable[float] = (0.5, 0.75, 0.9, 0.95),
        out: str | Path | None = None,
        checkpoint: str | Path | None = None,
        resume: str | Path | None = None,
        retry_uncertain: bool = False,
        min_f1: float | None = None,
        telemetry: Telemetry | None = None,
    ) -> dict:
        """Return a report dict. Change rule_id whenever a checkpointed rule changes."""
        from argparse import Namespace

        if type(retry_uncertain) is not bool:
            raise TypeError("retry_uncertain must be a boolean")
        if not callable(rule) or (checkpoint and resume):
            raise ValueError("Provide a callable and at most one journal path")
        if (checkpoint or resume or rule_id is not None) and (
            not isinstance(rule_id, str) or not rule_id.strip()
        ):
            raise ValueError("A stable, versioned rule_id is required for checkpoints")
        args = Namespace(
            dataset=Path(dataset),
            rule=rule,
            rule_id=rule_id,
            thresholds=list(thresholds),
            out=Path(out) if out else None,
            checkpoint=checkpoint,
            resume=resume,
            retry_uncertain=retry_uncertain,
            min_f1=min_f1,
            live=False,
            model=None,
            budget=None,
            usd_in=None,
            usd_out=None,
            word=False,
            ignore_case=False,
            reuse=None,
            stop_at=None,
        )
        if not args.thresholds:
            raise ValueError("At least one threshold is required")
        with operation(telemetry, "benchmark.run", method="run") as obs:
            rows, digest = load(args)
            with export_target(args.out) as publish:
                report = build(args, rows, digest)
                publish(report)
            if obs is not None:
                obs.measure("benchmark.cases", report["n"])
                obs.finish(report["status"])
        return report

    @staticmethod
    def compare(
        before: str | Path,
        after: str | Path,
        *,
        before_engine: str | None = None,
        after_engine: str | None = None,
        threshold: float = 0.95,
        telemetry: Telemetry | None = None,
    ) -> dict:
        """Recompute both sides at a shared cutoff without invoking any provider."""
        with operation(telemetry, "benchmark.compare", method="compare"):
            try:
                return _comparison(
                    before,
                    after,
                    before_engine=before_engine,
                    after_engine=after_engine,
                    threshold=threshold,
                )
            except (
                KeyError,
                TypeError,
                AttributeError,
                IndexError,
                OverflowError,
            ) as error:
                raise ValueError("Invalid benchmark report") from error


def compare_cli(args):
    try:
        result = Benchmark.compare(
            *args.reports,
            before_engine=args.before_engine,
            after_engine=args.after_engine,
            threshold=args.threshold,
        )
        with export_target(args.out) as publish:
            publish(result)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, RecursionError):
        print(
            "Check report paths, matching datasets, complete coverage, engine selection and output.",
            file=sys.stderr,
        )
        return 2
