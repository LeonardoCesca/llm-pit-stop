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

The benchmark alternates AB/BA order, includes a warmup per interpreter and
reports raw observations, median and nearest-rank p95. Supply an optional
`--reference-python` for a third interpreter (such as the original candidate);
all three orderings rotate and reverse. Timings measure local guard processing,
SQLite checkpoint writes and cache reads, sequential and concurrent async
steps, and the maximum event-loop tick interval during a real SQLite writer
reservation. They do not measure LLM latency, billing or remote inference.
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

## Initial candidate evidence (local, 2026-12-29; superseded by review below)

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


## Performance review before publication

A direct executor/SQL optimization alone was insufficient. The final candidate
uses a loop-local, database-scoped FIFO admission queue so concurrent agent
steps no longer occupy many executor threads competing for the same SQLite
writer lock. It uses one executor future (not an extra coroutine task), preserves
context variables, and reads DONE results without taking a writer reservation.
Claims are rechecked atomically under BEGIN IMMEDIATE; transitions are
conditional on the current attempt/state. SQLite FULL synchronization and both
durable commits per new step are unchanged. No new dependency or schema.

A cancelled queued claim leaves no attempt; in-flight claims and commits
still drain safely. The queue is not a global lock: synchronous callers,
other event loops and processes coordinate via SQLite. Same-database async
lookups may wait behind an already-admitted operation. Callbacks never run
under the queue gate.

The final installed-wheel comparison used 24 repetitions for each of three
interpreters, 30 steps per repetition, rotated/reversed order, one warmup
per interpreter, and a real 100 ms writer reservation with a nominal 5 ms
event-loop ticker. See the [raw results and wheel hashes](benchmarks/release-results/reliability-0.6.1-performance-review.json).
All times are ms (median / nearest-rank p95).

| Workload | Published 0.6.0 | Initial 0.6.1 | Optimized 0.6.1 |
| --- | ---: | ---: | ---: |
| 3,000 guard chunks | 28.59 / 40.10 | 26.32 / 40.75 | 27.67 / 45.40 |
| 30 sync steps | 16.54 / 27.74 | 17.38 / 27.17 | 15.78 / 30.54 |
| 30 sync cache hits | 5.45 / 11.26 | 5.49 / 10.83 | 5.97 / 12.61 |
| 30 async steps, sequential | 16.41 / 29.45 | 42.90 / 100.83 | 48.27 / 83.55 |
| 30 async cache hits | 6.18 / 11.92 | 14.98 / 34.46 | 15.75 / 27.63 |
| 30 async steps, concurrent | 17.03 / 46.93 | 105.98 / 155.95 | 35.68 / 74.56 |
| Maximum event-loop tick with writer reserved | 106.06 / 136.96 | 6.42 / 15.51 | 7.14 / 31.98 |

For concurrent async steps, the optimized candidate reduced median wall time
by 66.3% and p95 by 52.2% versus the initial candidate.
Sequential async p95 improved by 17.1%, while median increased; the
optimized async median still exceeds the published synchronous-DB baseline
by 1.06 ms per step. Under a real reserved writer,
published 0.6.0 stalled the event loop for approximately 106 ms median,
versus 7 ms for the optimized candidate. The optimized p95 tick interval
was worse than the initial candidate in this run, but better than 0.6.0.

Synchronous and Guard timings vary across local trials; no across-the-board
performance improvement is established. The safe asynchronous API deliberately
trades local dispatch overhead for event-loop responsiveness. Do not disable
FULL synchronization or merge claims and results into a single transaction to
improve a synthetic benchmark. The synchronous API remains available for
local latency-sensitive applications that do not require an async event loop.

The optimized wheel passed 306 offline tests (one paid live test excluded),
including new queue cancellation, cross-database independence, cached reads
under a reserved writer, context propagation and all prior recovery coverage.
The candidate wheel hash predates documentation-only changes to this report.
Re-run CI on the updated PR before publication. No real Jev/provider charges
were incurred.
