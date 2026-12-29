"""Paired, offline release benchmark. Run against two installed wheels.

No version is installed automatically, and no provider is called.
"""
import argparse
import asyncio
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter_ns


def p95(samples):
    return sorted(samples)[(95 * len(samples) + 99) // 100 - 1]


def worker(count):
    from importlib.metadata import version
    from llm_pit_stop import AgentRun, Guard

    def measure(fn):
        start = perf_counter_ns()
        fn()
        return (perf_counter_ns() - start) / 1e6

    def guard():
        assert sum(len(x) for x in Guard.text(stop_at="STOP").wrap(
            iter(["text "] * (count * 100) + ["STOP"]))) == count * 500

    results = {"guard_ms": measure(guard)}
    with tempfile.TemporaryDirectory() as folder:
        run = AgentRun(Path(folder) / "agent.db", run_id="sync", workflow_version="1")

        def steps():
            for i in range(count):
                assert run.step(str(i), lambda _, i=i: i, input=i) == i

        def replay():
            for i in range(count):
                assert run.step(str(i), lambda _: 1 / 0, input=i) == i

        results["sync_steps_ms"] = measure(steps)
        results["sync_replay_ms"] = measure(replay)
        arun = AgentRun(Path(folder) / "async.db", run_id="async", workflow_version="1")

        async def async_steps():
            for i in range(count):
                async def callback(_, i=i):
                    return i
                assert await arun.astep(str(i), callback, input=i) == i

        results["async_steps_ms"] = measure(lambda: asyncio.run(async_steps()))
    return {"version": version("llm-pit-stop"), "samples": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-python")
    parser.add_argument("--candidate-python")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.count <= 1000 or not 1 <= args.repeats <= 100:
        parser.error("count/repeats outside supported range")
    if args.worker:
        print(json.dumps(worker(args.count)))
        return
    if not args.baseline_python or not args.candidate_python:
        parser.error("two installed-wheel interpreters are required")
    versions = {}
    measured = {"baseline": {}, "candidate": {}}
    script = Path(__file__).resolve()
    interpreters = {"baseline": Path(args.baseline_python).absolute(),
                    "candidate": Path(args.candidate_python).absolute()}
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    with tempfile.TemporaryDirectory() as cwd:
        def sample(label):
            result = json.loads(subprocess.check_output(
                [str(interpreters[label]), "-I", str(script), "--worker", "--count", str(args.count)],
                cwd=cwd, env=env, text=True, timeout=120))
            if label in versions and versions[label] != result["version"]:
                raise RuntimeError("installed version changed during measurement")
            versions[label] = result["version"]
            return result["samples"]

        # One untimed warmup per interpreter, then alternate AB/BA ordering.
        for label in interpreters:
            sample(label)
        for i in range(args.repeats):
            for label in (("baseline", "candidate") if i % 2 == 0 else ("candidate", "baseline")):
                for key, val in sample(label).items():
                    measured[label].setdefault(key, []).append(val)
    summary = {}
    for key in measured["baseline"]:
        summary[key] = {}
        for label in measured:
            values = measured[label][key]
            summary[key][label] = {"p50_ms": statistics.median(values), "p95_ms": p95(values)}
    print(json.dumps({"versions": versions, "count": args.count, "repeats": args.repeats,
                      "summary": summary, "raw_ms": measured}, indent=2))


if __name__ == "__main__":
    main()
