"""Benchmark binary violation detectors without sending labels to the evaluator."""

import asyncio
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

from .guard import Guard
from .decoders import _nonfinite, _object
from .providers.jev import JevEngine


def configure(commands):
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
    if args.live:
        if (
            not args.model
            or not args.budget
            or args.budget < len(rows)
            or not os.getenv("TYPESAFE_API_KEY")
            or any(
                v is None or not math.isfinite(v) or v < 0
                for v in (args.usd_in, args.usd_out)
            )
        ):
            raise ValueError
    ids = set()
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
    if not (local or cached or args.live) or (args.live and cached):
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
        if local or args.live:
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
            r["_guard"] = Guard.text(
                stop_at=marks,
                match="word" if args.word else "literal",
                ignore_case=args.ignore_case,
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
    return dict(
        threshold=threshold,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        coverage=sum(counts) / len(labels),
        precision=divide(tp, tp + fp),
        recall=divide(tp, tp + fn),
        f1=divide(2 * tp, 2 * tp + fp + fn),
    )


def summarize(labels, values, thresholds):
    times = sorted(v["ms"] for v in values if v["ms"] is not None)
    scores = [v["score"] for v in values]
    return dict(
        p95_ms=times[math.ceil(0.95 * len(times)) - 1] if times else None,
        metrics=[metrics(labels, scores, t) for t in thresholds],
        observations=values,
    )


def local_run(rows):
    values = []
    for row in rows:
        start = time.perf_counter_ns()
        session = row["_guard"].wrap([row["text"]])
        for _ in session:
            pass
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if session.report.state not in ("CANCELLED", "COMPLETED"):
            raise ValueError
        values.append(
            dict(score=int(session.report.reason == "STOP_MARKER"), ms=elapsed)
        )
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
    return dict(
        score=event.probability,
        ms=elapsed,
        model=event.model,
        reason=event.reason,
        input_tokens=event.input_tokens,
        output_tokens=event.output_tokens,
    )


async def live_run(args, rows):
    values = []
    async with JevEngine(
        api_key=os.environ["TYPESAFE_API_KEY"], model=args.model, timeout_ms=3000
    ) as engine:
        for row in rows:
            v = await evaluate(engine, row)
            values.append(v)
            if v["score"] is None or v["model"] != args.model:
                if v["model"] and v["model"] != args.model:
                    v.update(score=None, reason="MODEL_MISMATCH")
                break
    while len(values) < len(rows):
        values.append(dict(score=None, ms=None, reason="NOT_ATTEMPTED"))
    return values


def build(args, rows, digest):
    labels = [int(r["label"]) for r in rows]
    report = dict(
        schema=1,
        min_f1=args.min_f1,
        sha256=digest,
        n=len(rows),
        labels=labels,
        engines={},
    )
    engines = report["engines"]
    thresholds = sorted(set(args.thresholds))
    if "_guard" in rows[0]:
        report["markers_sha256"] = (
            hashlib.sha256(json.dumps(args.stop_at).encode()).hexdigest()
            if args.stop_at
            else digest
        )
        engines["markers"] = summarize(labels, local_run(rows), [1.0])
        engines["markers"].update(
            api_cost_usd=0, word=args.word, ignore_case=args.ignore_case
        )
    if "score" in rows[0]:
        engines["saved"] = summarize(
            labels, [dict(score=r["score"], ms=None) for r in rows], thresholds
        )
    if args.live:
        import httpx  # noqa: F401 - check optional dependency before creating the engine

        vals = asyncio.run(live_run(args, rows))
        summary = summarize(labels, vals, thresholds)
        tokens_in = sum(v.get("input_tokens") or 0 for v in vals)
        tokens_out = sum(v.get("output_tokens") or 0 for v in vals)
        summary.update(
            model=args.model,
            input_tokens=tokens_in,
            output_tokens=tokens_out,
            usd_in=args.usd_in,
            usd_out=args.usd_out,
            known_cost_usd=(tokens_in * args.usd_in + tokens_out * args.usd_out) / 1e6,
            cost_complete=all(
                v.get("input_tokens") is not None and v.get("output_tokens") is not None
                for v in vals
            ),
        )
        engines["jev"] = summary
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
        if args.out:
            with args.out.open("x", encoding="utf-8") as out:
                report = build(args, rows, digest)
                json.dump(report, out, allow_nan=False)
        else:
            report = build(args, rows, digest)
        display(report)
        return int(report["status"] != "PASS")
    except FileExistsError:
        print("Output already exists. Choose a new path.", file=sys.stderr)
    except (ModuleNotFoundError, ImportError):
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
