"""Persist and validate metadata-only benchmark artifacts."""

from datetime import datetime, timezone
from hashlib import sha256
from importlib import metadata
import json
from math import isfinite
import os
from pathlib import Path
import platform
import subprocess
import sys
import tomllib

from .dataset import decode
from .experiment import PROTOCOL, observation


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 1
STATUSES = {"UNCLASSIFIED", "VALID", "ERROR", "NOT_ATTEMPTED", "UNCERTAIN"}
ACTIONS = {"CONTINUE", "PAUSE", "CANCEL"}
_KEYS = set(observation("A", "", "UNCLASSIFIED"))
REASONS = {
    "STOP_MARKER", "NO_MARKER", "SEMANTIC_VIOLATION", "BELOW_THRESHOLD",
    "MODEL_MISMATCH", "TIMEOUT", "AUTH_ERROR", "RATE_LIMIT", "REQUEST_ERROR",
    "PROVIDER_ERROR", "INVALID_RESPONSE", "ENGINE_ERROR", "REDACTION_ERROR",
    "BUDGET_EXHAUSTED", "NOT_ATTEMPTED", "UNCERTAIN_BILLING",
}


def utc():
    return datetime.now(timezone.utc).isoformat()


def canonical(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def digest(data):
    return sha256(data).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def machine():
    cpu = platform.processor()
    if not cpu and Path("/proc/cpuinfo").is_file():
        cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")), "")
    return {
        "python": sys.version, "os": platform.platform(), "cpu": cpu or platform.machine(),
        "logical_cpus": os.cpu_count(), "load_average": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
    }


def manifest(kind, corpus_sha, *, config=None, artifacts=None, **fields):
    with (ROOT / "pyproject.toml").open("rb") as file:
        version = tomllib.load(file)["project"]["version"]
    return {
        "schema": SCHEMA, "kind": kind, "sha256": corpus_sha, "version": version, "git_sha": git("rev-parse", "HEAD"),
        "runtime_tree": git("rev-parse", "HEAD:llm_pit_stop"), "protocol_sha256": digest(canonical(PROTOCOL).encode()),
        "environment": machine(), "artifacts": artifacts,
        "dependencies": {d.metadata["Name"]: d.version for d in sorted(
            metadata.distributions(), key=lambda d: d.metadata["Name"].lower()
        )},
        "seed": 304, "configuration": config if config is not None else PROTOCOL,
        "requested_model": None, "effective_model": None, "tariff": None,
        "attempts_authorized": 0, "attempts_made": 0, "started_utc": utc(), "finished_utc": None,
    } | fields


def create(path, data):
    path.mkdir(parents=True, exist_ok=False)
    save_json(path / "manifest.json", data)


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes((json.dumps(data, ensure_ascii=True, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
    temporary.replace(path)


def append(path, data):
    with path.open("ab") as file:
        file.write((canonical(data) + "\n").encode())
        file.flush()
        os.fsync(file.fileno())


def rows_from(raw):
    return [decode(line) for line in raw.decode("utf-8").split("\n") if line]


def read_run(path, corpus_sha):
    data = decode((path / "manifest.json").read_bytes())
    if data["schema"] != SCHEMA or data["sha256"] != corpus_sha:
        raise ValueError("run schema or corpus digest differs")
    if data["protocol_sha256"] != digest(canonical(PROTOCOL).encode()):
        raise ValueError("run protocol digest differs")
    raw = (path / "observations.jsonl").read_bytes()
    if digest(raw) != data["observations_sha256"]:
        raise ValueError("observations digest differs")
    return data, rows_from(raw)


def index(cases, rows, methods):
    ids = {case.id for case in cases}
    indexed = {method: {} for method in methods}
    for row in rows:
        method, identifier = row["method"], row["id"]
        if method not in indexed or identifier not in ids or identifier in indexed[method]:
            raise ValueError("duplicate or unexpected observation ID or method")
        if set(row) != _KEYS or row["status"] not in STATUSES or row["reason"] not in REASONS | {None}:
            raise ValueError("invalid observation metadata")
        if any(row[key] not in ACTIONS | {None} for key in ("recommended", "applied")):
            raise ValueError("invalid observed action")
        if row["score"] is not None:
            if method != "E" or type(row["score"]) not in (int, float) or not 0 <= row["score"] <= 1:
                raise ValueError("invalid probability")
        if method == "E" and ((row["status"] == "VALID") != (row["score"] is not None)):
            raise ValueError("assessment status and score disagree")
        for key in ("input_tokens", "output_tokens"):
            if row[key] is not None and (type(row[key]) is not int or row[key] < 0):
                raise ValueError("invalid token usage")
        for key in ("first_ms", "evaluator_ms", "unit_ms", "session_ms", "extra_unit_ms", "known_usd"):
            if row[key] is not None and (type(row[key]) not in (float, int) or not isfinite(row[key])
                                         or (key != "extra_unit_ms" and row[key] < 0)):
                raise ValueError("invalid timing or billing metadata")
        if type(row["attempted"]) is not bool or type(row["first_connection"]) is not bool:
            raise ValueError("invalid attempt metadata")
        if row["model"] is not None and (
            not isinstance(row["model"], str) or not row["model"] or len(row["model"]) > 256
            or not row["model"].isprintable() or any(c.isspace() for c in row["model"])
        ):
            raise ValueError("invalid model metadata")
        indexed[method][identifier] = row
    if any(indexed[method].keys() != ids for method in methods):
        raise ValueError("observations do not cover the expected IDs")
    return indexed


def finish(path, data, rows, metrics, report):
    raw = "".join(canonical(row) + "\n" for row in rows).encode()
    (path / "observations.jsonl").write_bytes(raw)
    save_json(path / "metrics.json", metrics)
    (path / "REPORT.md").write_bytes(report.encode("utf-8"))
    data["observations_sha256"] = digest(raw)
    data["finished_utc"] = utc()
    save_json(path / "manifest.json", data)


def table(summaries, note):
    lines = [
        "| Method | n | Coverage | Precision | Recall | F1 | p95 (ms) | USD/1,000 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, values in summaries.items():
        cells = [values.get(k) for k in ("n", "coverage", "precision", "recall", "f1", "p95_ms", "usd_per_1000")]
        rendered = " | ".join("N/D" if item is None else f"{item:.6g}" for item in cells)
        lines.append(f"| {label} | {rendered} |")
    return "\n".join(lines) + "\n\n" + note + "\n"
