"""Offline CLI. Never print recorded content unless explicitly requested."""

import json
import sys
from pathlib import Path

from .guard import Guard
from .recording import Recording


def configure(commands):
    record = commands.add_parser(
        "record", allow_abbrev=False, help="Save stdin, one chunk per line."
    )
    record.add_argument("path", type=Path)
    replay = commands.add_parser(
        "replay",
        allow_abbrev=False,
        help="Replay a local recording without a generator.",
    )
    replay.add_argument("path", type=Path)
    replay.add_argument(
        "--speed",
        type=float,
        help="Original speed = 1, twice as fast = 2. Default: instant.",
    )
    replay.add_argument("--stop-at", action="append")
    replay.add_argument("--show-text", action="store_true")
    replay.add_argument(
        "--debug",
        action="store_true",
        help="Inspect individual chunks, including text.",
    )
    commands.add_parser("demo-replay", help="Try two rules on one synthetic recording.")


def debug(rec):
    print(
        json.dumps(dict(source=rec.state, partial=rec.partial, chunks=len(rec.events)))
    )
    if not rec.events:
        return
    index = 0
    while True:
        at, chunk = rec.events[index]
        print(json.dumps(dict(chunk=index + 1, ms=at / 1e6, text=chunk)))
        try:
            cmd = input("[N]ext [B]ack [R]estart [Q]uit > ").strip().lower()
        except EOFError:
            return
        if cmd == "q":
            return
        if cmd == "r":
            index = 0
        if cmd == "n":
            index = min(len(rec.events) - 1, index + 1)
        if cmd == "b":
            index = max(0, index - 1)


def demo():
    calls = 0

    def source():
        nonlocal calls
        calls += 1
        yield "Order 42"
        yield " | approved [EN"
        yield "D] extra"

    rec = Recording.capture(source())
    results = []
    for marker in (" |", "[END]"):
        session = Guard.text(stop_at=marker).wrap(rec.replay())
        results.append("".join(session))
    print(
        json.dumps(
            dict(
                simulated=True,
                source_calls=calls,
                replays=len(results),
                results=results,
            )
        )
    )
    return int(calls != 1 or results != ["Order 42", "Order 42 | approved "])


def run(args):
    try:
        if args.command == "demo-replay":
            return demo()
        if args.command == "record":
            if args.path.exists():
                raise FileExistsError
            rec = Recording.capture(sys.stdin)
            rec.save(args.path)
            print(
                json.dumps(
                    dict(chunks=len(rec.events), duration_ms=rec.duration_ns / 1e6)
                )
            )
            return 0
        rec = Recording.load(args.path)
        if args.debug:
            if args.speed is not None or args.stop_at or args.show_text:
                raise ValueError
            debug(rec)
            return 0
        source = rec.replay(speed=args.speed)
        session = (
            Guard.text(stop_at=args.stop_at).wrap(source) if args.stop_at else None
        )
        output = "".join(session if session is not None else source)
        result = dict(
            source=rec.state,
            partial=rec.partial,
            failure=rec.failure,
            recorded_chunks=len(rec.events),
            duration_ms=rec.duration_ns / 1e6,
            replay=session.report.state if session is not None else "COMPLETED",
            reason=session.report.reason if session is not None else None,
            output_bytes=len(output.encode()),
        )
        if args.show_text:
            result["text"] = output
        print(json.dumps(result))
        return int(result["replay"] == "ERROR")
    except FileExistsError:
        print("Recording exists. Choose a new file.", file=sys.stderr)
    except (OSError, ValueError, BufferError, OverflowError, RecursionError):
        print(
            "Check recording, size limit, path and playback options.", file=sys.stderr
        )
    return 2
