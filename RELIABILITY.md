# Reliability & Validation (0.6.1)

A maintenance release, not an agent framework. Existing public APIs, step
identities, input fingerprints, and SQLite schemas stay compatible with 0.6.0.

## Acceptance gates

- All existing offline tests and new regression tests pass.
- Published 0.6.0 wheel is the baseline; compare installed wheels, not checkout imports.
- Existing SQLite journals reopen without migration or callback repetition.
- Cancellation during a database claim never starts the callback; cancellation
  during an already-committed result preserves DONE.
- A returned callback whose result cannot be saved requires reconciliation.
- A remote cancellation failure or unsupported hook never becomes CONFIRMED.
- CI tests Linux/Windows Python 3.11–3.14 and macOS Python 3.12 with and without Jev.
- Build and install wheel, validate from outside the source path.

## Reproduce

```sh
python -m pip install ".[test,jev]"
python -m pytest -m "not live"
python -m benchmarks.run validate
python -m benchmarks.run offline --out runs/reliability-local
python -m build
```

Run the paired offline benchmark against two virtual environments containing
the published baseline and candidate wheel:

```sh
python -m benchmarks.reliability --baseline-python /path/to/baseline/python --candidate-python /path/to/candidate/python
```

The benchmark alternates AB/BA order, includes a warmup per version and
reports raw observations, median and nearest-rank p95. Timings measure local
guard processing, SQLite checkpoint writes and cache reads, and sequential
async steps. They do not measure LLM latency, billing or remote inference.
No timing threshold is enforced across heterogeneous runners.

## Live evidence remains separate

The existing 1,000-case benchmark is synthetic; the audit does not establish
calibration or real-world precision. Review [deadline benchmark instructions](benchmarks/README.md)
and the [semantic evaluation contract](SEMANTIC_EVALUATION.md).
Run one authorized live smoke request before approving a separately budgeted
held-out comparison. Record precision, recall, F1, false blocks, coverage,
p95, reported usage and cost estimates, with model and pricing pinned.
A failed or missing assessment is not a negative classification.
No paid calls are made by routine CI.

Remote-cancel tests exercise caller-supplied hooks using local fixtures:
confirmed, requested, failed, timeout and unsupported. Local source cleanup
is independent of remote acknowledgement; disconnect is not proof that
provider-side inference stopped. Native provider adapters and real-provider
cancellation evidence remain the separate 0.6.2 scope.

## Feedback and release discipline

This patch addresses the recovery and accurate cancellation reporting themes.
Keep the repository private until after 1.0.0. Use incremental PRs and
offline regression gates; no public benchmark claim without reproducible
evidence. Future features (native cancellation, budget guard and durable
streaming recovery) remain separate changes.
