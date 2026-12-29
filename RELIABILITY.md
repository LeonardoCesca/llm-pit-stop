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

## Candidate evidence (local, 2026-12-29)

The 0.6.0 public wheel and 0.6.1 built candidate were installed into separate
environments. Public exports matched, and a SQLite journal created by 0.6.0
reopened in the candidate without another callback. The local offline suite
passed 303 tests (one paid live test excluded); 100 concurrent async steps
were committed, reopened, and replayed without repeating a callback.

Two paired runs of 20 repetitions each measured 30 checkpointed steps per trial.
See [raw samples and wheel hashes](benchmarks/release-results/reliability-0.6.1.json).
The candidate wheel predates documentation-only changes to this report.

| Workload | Baseline p95, runs 1 / 2 (ms) | Candidate p95, runs 1 / 2 (ms) |
| --- | ---: | ---: |
| 3,000 guard chunks | 36.30 / 35.07 | 36.75 / 43.46 |
| 30 synchronous steps | 23.68 / 19.61 | 36.40 / 31.61 |
| 30 synchronous cache hits | 8.70 / 6.24 | 9.70 / 8.80 |
| 30 asynchronous steps | 30.92 / 18.93 | 70.87 / 65.23 |

The async median increased from 16.02/15.34 ms to 46.74/43.31 ms for
30 steps (roughly 1 ms extra per step). This is a measured trade-off for
moving blocking I/O off the event loop and finishing transactions safely
during cancellation. Sync timings also varied; the second run did not
establish an across-the-board performance improvement. Review these
numbers before merging; low-latency local workloads may prefer the sync
API. No claim of unchanged performance or provider-token savings.

The frozen 1,000-case synthetic dataset completed locally with coverage 1.0
for all three classifiers: literal F1 0.470588, numeric F1 0.666667,
contextual F1 0.8. All three used zero paid API calls. Jev results remain
unmeasured in this run; no model comparison or production accuracy claim.
