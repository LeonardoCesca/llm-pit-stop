"""Prepare two wheel environments and measure them in separate processes."""

import argparse
from contextlib import contextmanager
import itertools
import json
from pathlib import Path
import subprocess
import sys
from tempfile import gettempdir
import venv
from zipfile import ZipFile

from .dataset import CORPUS_SHA, decode
from .metrics import nearest
from .records import ROOT, create, digest, finish, git, machine, manifest, save_json, table


_OFFICIAL_SHA = "436ce348cac67af27f84cea7c5242c531b1a2ec9e4c86d50b47822677fd04665"
_BASE_SHA = "fbf46a11aa73bc13195940df997d8346fbc31598"
_WORKER = Path(__file__).with_name("worker.py").resolve()
_DEFAULT_ENVS = Path(gettempdir()) / f"llm-pit-stop-bench-{digest(str(ROOT).encode())[:12]}"


def _python(path):
    return path / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def _verify_runtime(wheel, revision):
    names = git("ls-tree", "-r", "--name-only", revision, "--", "llm_pit_stop").splitlines()
    with ZipFile(wheel) as archive:
        packaged = {name for name in archive.namelist() if name.startswith("llm_pit_stop/") and not name.endswith("/")}
        if packaged != set(names):
            raise ValueError("wheel contents differ from the source runtime tree")
        for name in names:
            expected = subprocess.check_output(["git", "show", f"{revision}:{name}"], cwd=ROOT)
            if expected.replace(b"\r\n", b"\n") != archive.read(name).replace(b"\r\n", b"\n"):
                raise ValueError(f"wheel runtime differs from the recorded commit at {name}")


def prepare(args):
    base, candidate = args.baseline_wheel.resolve(), args.candidate_wheel.resolve()
    if digest(base.read_bytes()) != _OFFICIAL_SHA:
        raise ValueError("baseline wheel does not match the published 0.3.0 digest")
    if not candidate.is_file():
        raise ValueError("build the candidate wheel before preparing environments")
    work = args.envs.resolve()
    if work.is_relative_to(ROOT):
        raise ValueError("wheel environments must be outside the checkout")
    candidate_revision = git("rev-parse", args.candidate_sha)
    _verify_runtime(base, _BASE_SHA)
    _verify_runtime(candidate, candidate_revision)
    work.mkdir(parents=True, exist_ok=False)
    prepared = {}
    for arm, wheel, revision in (("baseline", base, _BASE_SHA), ("candidate", candidate, candidate_revision)):
        environment = work / arm
        venv.EnvBuilder(with_pip=True).create(environment)
        python = _python(environment)
        subprocess.run([str(python), "-I", "-m", "pip", "--isolated", "install", "--no-index",
                        "--no-deps", str(wheel)], cwd=work, check=True, capture_output=True)
        (environment / wheel.name).write_bytes(wheel.read_bytes())
        prepared[arm] = {"wheel": wheel.name, "sha256": digest(wheel.read_bytes()), "git_sha": revision,
                         "runtime_tree": git("rev-parse", f"{revision}:llm_pit_stop")}
    save_json(work / "environments.json", prepared)


@contextmanager
def _worker(work, arm, info):
    environment = work / arm
    if not _python(environment).exists() or not (environment / info["wheel"]).exists():
        raise ValueError("baseline or candidate artifact is missing; run benchmarks.run prepare first")
    if digest((environment / info["wheel"]).read_bytes()) != info["sha256"]:
        raise ValueError("prepared wheel digest differs")
    with subprocess.Popen([str(_python(environment)), "-I", "-u", str(_WORKER)],
                          cwd=work, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, encoding="utf-8", bufsize=1) as process:
        def invoke(command, **payload):
            process.stdin.write(json.dumps({"command": command, **payload}) + "\n")
            process.stdin.flush()
            line = process.stdout.readline()
            if not line:
                raise ValueError(f"{arm} interpreter stopped unexpectedly")
            result = decode(line)
            if "error" in result:
                raise ValueError(f"{arm} workload failed: {result['error']}")
            return result["result"]
        try:
            result = invoke("metadata")
            if not Path(result["path"]).is_relative_to(environment) or ROOT in Path(result["path"]).parents:
                raise ValueError(f"{arm} must import its installed wheel outside the checkout")
            yield invoke, result
        finally:
            process.stdin.close()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()


def _id(scenario):
    return "-".join(map(str, scenario))


def scenarios():
    yield from itertools.product(("text",), (1, 1000, 10_000),
                                ("normal", "early", "middle", "late"), ("block", "fixed", "split"))
    yield from itertools.product(("jsonl", "semantic"), (1, 1000, 10_000), ("normal", "middle"), ("fixed",))


def _summary(values):
    result = {key: {name: nearest([row[key] for row in values if row[key] is not None], q)
                    for name, q in (("p50", .5), ("p95", .95))}
              for key in ("first_ms", "first_unit_ms", "terminal_unit_ms", "session_ms", "evaluator_ms")}
    delivered = values[0]["delivered"]
    duration = result["session_ms"]["p50"]
    return result | {"units_per_second": 1000 * delivered / duration if duration else None}


def _measure(workers, scenario, repeats):
    arms = ("baseline", "candidate")
    for index in range(3):
        for arm in arms[index % 2:] + arms[:index % 2]:
            workers[arm]("sample", scenario=scenario)
    pairs = []
    for index in range(repeats):
        order = arms[index % 2:] + arms[:index % 2]
        pairs.append({arm: workers[arm]("sample", scenario=scenario) for arm in order})
    result = {arm: _summary([pair[arm] for pair in pairs]) for arm in arms}
    memory = {arm: workers[arm]("memory", scenario=scenario)["peak_bytes"] for arm in arms}
    deltas = {
        key: [pair["candidate"][key] - pair["baseline"][key] for pair in pairs
              if pair["candidate"][key] is not None and pair["baseline"][key] is not None]
        for key in ("first_ms", "first_unit_ms", "terminal_unit_ms", "session_ms", "evaluator_ms")
    }
    diff = {}
    alerts = []
    for key, values in deltas.items():
        diff[key] = {"p50": nearest(values, .5), "p95": nearest(values, .95), "n": len(values)}
        b, c = (result[arm][key]["p95"] for arm in arms)
        if b is not None and c is not None and c - b >= .1 and c > b * 1.10:
            alerts.append(key)
    if memory["candidate"] > 1.15 * memory["baseline"]:
        alerts.append("peak_bytes")
    return result | {"paired_delta_ms": diff, "peak_bytes": memory, "alerts": alerts}, [
        {"scenario": _id(scenario), "iteration": index + 1,
         "order": "AB" if index % 2 == 0 else "BA", **pair}
        for index, pair in enumerate(pairs)
    ]


def perform(args):
    work = args.envs.resolve()
    try:
        prepared = decode((work / "environments.json").read_bytes())
    except FileNotFoundError:
        raise ValueError("baseline environment is missing; download the official wheel and run benchmarks.run prepare") from None
    if args.repeats < 20:
        raise ValueError("perf requires at least 20 timed repetitions")
    if prepared["baseline"]["sha256"] != _OFFICIAL_SHA:
        raise ValueError("baseline artifact hash differs from the official 0.3.0 wheel")
    if prepared["candidate"]["runtime_tree"] != git("rev-parse", "HEAD:llm_pit_stop"):
        raise ValueError("candidate wheel was prepared for a different runtime tree")
    tasks = [scenario for scenario in scenarios() if not args.only or _id(scenario) in args.only]
    if not tasks or (args.only and len(set(args.only)) != len(tasks)):
        raise ValueError("requested workload is unknown")
    data = manifest("perf", CORPUS_SHA, artifacts=prepared,
                    config={"repeats": args.repeats, "warmups": 3, "scenarios": [_id(s) for s in tasks]})
    create(args.out, data)
    with _worker(work, "baseline", prepared["baseline"]) as (base, base_meta), \
            _worker(work, "candidate", prepared["candidate"]) as (candidate, candidate_meta):
        if base_meta["version"] != args.baseline or base_meta["python"] != candidate_meta["python"]:
            raise ValueError("baseline version or paired Python interpreters differ")
        if {k: v for k, v in base_meta["dependencies"].items() if k != "llm-pit-stop"} != {
            k: v for k, v in candidate_meta["dependencies"].items() if k != "llm-pit-stop"
        }:
            raise ValueError("paired dependencies differ")
        workers = {"baseline": base, "candidate": candidate}
        data["interpreters"] = {"baseline": base_meta, "candidate": candidate_meta}
        observations, results = [], {}
        for scenario in tasks:
            results[_id(scenario)], rows = _measure(workers, scenario, args.repeats)
            observations.extend(rows)
        concurrency = {
            arm: [invoke("concurrency", sessions=count) for count in (1, 10, 100)]
            for arm, invoke in workers.items()
        }
    metrics = {"workloads": results, "concurrency": concurrency,
               "alerts": {key: value["alerts"] for key, value in results.items() if value["alerts"]}}
    timings = {
        f"{task} / {arm}": {"n": args.repeats, "p95_ms": value[arm]["session_ms"]["p95"]}
        for task, value in results.items() for arm in ("baseline", "candidate")
    }
    note = ("Local wheel-to-wheel workloads. p95 uses nearest rank. Elapsed times are session wall time. "
            "Paired differences, raw samples and memory peaks are separate. Semantic workloads use an offline fixture. "
            "An alert calls for repetition under stable load.")
    data["finished_environment"] = machine()
    finish(args.out, data, observations, metrics, table(timings, note))


def main(argv):
    parser = argparse.ArgumentParser(prog="python -m benchmarks.run")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("prepare")
    build.add_argument("--baseline-wheel", required=True, type=Path)
    build.add_argument("--candidate-wheel", required=True, type=Path)
    build.add_argument("--candidate-sha", default="HEAD")
    run = commands.add_parser("perf")
    run.add_argument("--baseline", default="0.3.0", choices=["0.3.0"])
    run.add_argument("--repeats", type=int, default=20)
    run.add_argument("--out", required=True, type=Path)
    run.add_argument("--only", nargs="+")
    for command in (build, run):
        command.add_argument("--envs", type=Path, default=_DEFAULT_ENVS)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            prepare(args)
        else:
            perform(args)
    except (ValueError, FileNotFoundError, FileExistsError, subprocess.CalledProcessError) as error:
        print(f"FAIL — {error}", file=sys.stderr)
        return 2
    return 0
