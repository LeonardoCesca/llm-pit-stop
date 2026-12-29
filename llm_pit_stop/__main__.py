"""Demonstrate partial response capture with python -m llm_pit_stop."""

import argparse
import asyncio
import sys

from .adapters import AsyncIterableAdapter
from .session import Breakpoint


async def main() -> None:
    reading_tail = asyncio.Event()

    async def stream(prompt: str):
        yield f"{prompt}\n"
        yield "First part of the response."
        reading_tail.set()
        await asyncio.Future()
        yield "Later part of the response."

    session = Breakpoint(AsyncIterableAdapter(stream))
    try:
        await session.start("Example response")
        await reading_tail.wait()
        await session.pause()
        print(session.get_response())
        status = session.status()
        print(f"On pause {status.state} / {status.transport}")
    finally:
        await session.cancel()

    status = session.status()
    print(f"After cleanup {status.state} / {status.transport}")


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        self.print_usage(sys.stderr)
        self.exit(2, "Invalid arguments. See --help.\n")


def cli(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        asyncio.run(main())
        return 0

    from .semantic_demo import run_demo

    parser = _Parser(prog="python -m llm_pit_stop", description="Run a streaming guard demonstration.")
    commands = parser.add_subparsers(dest="command", required=True)
    semantic = commands.add_parser("demo-semantic", help="Compare shadow and enforce on synthetic text.")
    mode = semantic.add_mutually_exclusive_group(required=True)
    mode.add_argument("--auto", action="store_true", help="Run the offline simulation.")
    mode.add_argument("--live", action="store_true", help="Run one real synthetic Jev check.")
    semantic.add_argument("--budget", type=int, help="Explicitly allow one paid Jev call with --live.")
    semantic.add_argument("--model", help="Pinned TypeSafe model identifier for --live.")
    from . import benchmark
    benchmark.configure(commands)
    from . import replay_cli
    replay_cli.configure(commands)
    options = parser.parse_args(args)
    if options.command in ("record", "replay", "demo-replay"):
        return replay_cli.run(options)
    if options.command == "benchmark-compare":
        return benchmark.compare_cli(options)
    if options.command == "benchmark":
        return benchmark.run(options)
    if options.auto and (options.budget is not None or options.model is not None):
        parser.error("live options require --live")
    return asyncio.run(run_demo(live=options.live, budget=options.budget, model=options.model))


if __name__ == "__main__":
    raise SystemExit(cli())
