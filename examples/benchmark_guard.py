"""Compare offline stream paths. Copy this file out of the checkout for 0.1.0."""

import argparse
import asyncio
import gc
import json
import math
import platform
import statistics
import sys
import time
import tracemalloc
from importlib.metadata import PackageNotFoundError, version
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from llm_pit_stop import AsyncIterableAdapter, Breakpoint


def _lines(count):
    for index in range(count):
        yield '{"index":%d,"status":"OK"}\n' % index


async def _legacy(count, breakpoint=Breakpoint, adapter=AsyncIterableAdapter):
    async def stream(prompt):
        for line in _lines(count):
            yield line

    session = breakpoint(adapter(stream))
    try:
        await session.start("benchmark")
        while session.status().worker_pending:
            await asyncio.sleep(0)
        if session.get_response().count("\n") != count:
            raise RuntimeError("Legacy path lost records")
    finally:
        await session.cancel()


def _guarded(count, protected, package=None):
    if package is None:
        import llm_pit_stop as package

    guard = package.Guard.jsonl(rules=[package.AllowedValues("status", {"OK"})] if protected else [])
    with guard.wrap(_lines(count)) as session:
        if sum(1 for _ in session) != count:
            raise RuntimeError("Guarded path lost records")


def _measure(workloads, repeats):
    samples = {name: [] for name, _, _ in workloads}
    for _, _, run in workloads:
        for _ in range(3):
            run()
    for iteration in range(repeats):
        # Rotate measurements so a single workload does not own a time window.
        offset = iteration % len(workloads)
        for name, _, run in workloads[offset:] + workloads[:offset]:
            start = time.perf_counter_ns()
            run()
            samples[name].append((time.perf_counter_ns() - start) / 1_000_000)

    results = {}
    for name, count, run in workloads:
        gc.collect()
        tracemalloc.start()
        try:
            run()
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        timings = samples[name]
        median = statistics.median(timings)
        results[name] = {
            "records": count,
            "samples_ms": timings,
            "median_ms": median,
            "p95_ms": sorted(timings)[math.ceil(0.95 * repeats) - 1],
            "records_per_second": count * 1000 / median,
            "peak_bytes": peak,
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-only", action="store_true", help="Use with the 0.1.0 wheel")
    parser.add_argument("--published-package", type=Path, help="Path to the installed baseline package")
    parser.add_argument("--local-only", action="store_true", help="Pair the local paths with a 0.2.0 baseline")
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.local_only and (not args.published_package or args.legacy_only):
        parser.error("--local-only requires the installed 0.2.0 package and excludes --legacy-only")

    try:
        installed = version("llm-pit-stop")
    except PackageNotFoundError:
        installed = None
    with asyncio.Runner() as runner:
        workloads = [("legacy", 10_000, lambda: runner.run(_legacy(10_000)))]
        if args.published_package is not None:
            spec = spec_from_file_location(
                "_published_pit_stop", args.published_package / "__init__.py",
                submodule_search_locations=[str(args.published_package)],
            )
            published = module_from_spec(spec)
            sys.modules[spec.name] = published
            spec.loader.exec_module(published)
            workloads.insert(0, ("published_legacy", 10_000, lambda: runner.run(
                _legacy(10_000, published.Breakpoint, published.AsyncIterableAdapter)
            )))
            if args.local_only:
                if not hasattr(published, "Guard"):
                    parser.error("--local-only requires a baseline with Guard.jsonl")
                workloads += [
                    ("published_jsonl", 10_000, lambda: _guarded(10_000, False, published)),
                    ("published_protected", 10_000, lambda: _guarded(10_000, True, published)),
                ]
        if not args.legacy_only:
            workloads += [
                ("jsonl", 10_000, lambda: _guarded(10_000, False)),
                ("protected", 10_000, lambda: _guarded(10_000, True)),
            ]
            if not args.local_only:
                workloads.append(("protected_100k", 100_000, lambda: _guarded(100_000, True)))
        print(json.dumps({
            "python": platform.python_version(), "os": platform.platform(),
            "processor": platform.processor(), "installed_distribution": installed,
            "warmup_runs": 3, "repeats": args.repeats,
            "scenarios": _measure(workloads, args.repeats),
        }, indent=2))


if __name__ == "__main__":
    main()
