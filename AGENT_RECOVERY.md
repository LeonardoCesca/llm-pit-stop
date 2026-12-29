# Agent checkpoint & recovery (0.6.0)

Use AgentRun when a workflow performs several expensive operations (LLM requests,
retrieval, validation, tool calls) and needs to restart without repeating work.
This is a local execution journal, not an agent framework or an LLM client.

## Quick start

```python
from llm_pit_stop import AgentRun

run = AgentRun("agent.sqlite3", run_id="ticket-42", workflow_version="1")
ticket = run.step("fetch", lambda key: {"text": "Card declined"},
                  input={"ticket_id": 42}, retry_safe=True)
category = run.step("classify", lambda key: {"category": "payment"},
                    input=ticket, retry_safe=True)
print(category)
```

In an application, replace the callbacks with your existing functions. Run the
same workflow again with the same database, run ID, version, step IDs and inputs:
the callbacks for completed steps are not called. Use a new globally unique run
ID for a new job, and update the workflow version when the implementation,
model, prompt or configuration changes. Include all other relevant parameters
in the input. Assign distinct, stable IDs to repeated steps in loops.

For async callbacks use `await run.astep(...)` or `await run.atool(...)`.
Since 0.6.1, async step/tool methods run SQLite claims and writes in worker
threads. Operations targeting the same database on the same event loop are
admitted in FIFO order before occupying worker threads; other databases and
event loops remain independent. SQLite still protects claims across threads,
processes and event loops. Completed-step lookups do not reserve the SQLite
writer lock. Async lookups may wait behind an already-admitted operation in
the same loop. A claim cancelled while queued is abandoned without changing
the journal; a cancelled caller waits for an already-started transaction to
finish without blocking the event loop. If a claim commits during cancellation,
the callback is not started and the attempt requires reconciliation. If the result
commits during cancellation, it remains DONE. Constructor, status, history and
resolve are synchronous methods; offload them from latency-critical loops. Don't wrap
an entire external workflow in a single step if you need intermediate recovery.

## Failure and recovery

| State | Meaning | Next invocation |
| --- | --- | --- |
| DONE | Result committed | Returns stored JSON |
| FAILED | Callback raised an ordinary exception before returning | Blocks unless both retry flags are true |
| RUNNING | Claim committed; no definitive result | Blocks (another worker or a crash) |
| UNCERTAIN | Cancellation or callback returned but serialization/commit failed | Blocks |
| READY | Operator authorized retry | Executes a new attempt |

A callback receives a stable SHA-256 idempotency key, identical across attempts.
Forward it to an external system that supports idempotency. The default
`retry_safe=False` intentionally refuses to duplicate side effects.
For read-only or genuinely idempotent operations, set `retry_safe=True` at
the first invocation and `retry_failed=True` on a subsequent invocation
to retry a FAILED step. There is no automatic loop and no implicit paid retry.

After a crash, a charge might already have succeeded even though the caller
did not commit the result. Inspect metadata:

```python
print(run.status())
print(run.history())
```

After confirming that the former worker is no longer executing and checking
the authoritative external system, reconcile the current attempt:

```python
# Verified existing external receipt: do not call the tool again.
run.resolve("charge", attempt=1, result={"receipt": "verified"})
# OR, if the external system confirms retry is safe:
# run.resolve("charge", attempt=1, retry=True)
```

The exact attempt number is required so a stale operator cannot overwrite a
newer attempt. Never resolve an active worker. SQLite protects the local claim
and result, not external side effects: exactly-once delivery cannot be
guaranteed across both systems. The caller is responsible for reconciliation
and for external idempotency. Authorization to retry is not proof of safety.

## Persistence and limits

- SQLite is provided by Python; no third-party dependency or API key.
- Use a writable, persistent local filesystem; separate processes can share
  the same database. Network filesystems and multi-host distributed locking
  are not supported. Keep the database and SQLite sidecar files together.
- Individual input and output values must be JSON-compatible (objects with
  string keys, arrays, finite numbers, strings, booleans or null), at most
  1 MiB encoded. Only an input fingerprint is stored, not the input itself.
  Results are stored in plaintext; do not store secrets. Fingerprints are
  not encryption. Apply filesystem access controls and retention policies.
- No automatic TTL/deletion, distributed orchestration, or model-internal state
  restoration. A completed LLM response can be checkpointed as JSON; use
  existing Record & Replay to preserve partial/chunk-level stream history.
- The caller owns retries, tool implementations, and application-specific
  recovery policy. Reopening a journal does not start any callback.

## OpenTelemetry

Pass the existing optional `Telemetry` object as `telemetry=...`.
Spans named `llm_pit_stop.agent.step` carry only the kind and outcome.
Counters `llm_pit_stop.agent.steps`, `llm_pit_stop.agent.cache_hits`,
`llm_pit_stop.agent.retries` and histogram
`llm_pit_stop.agent.step.duration` (seconds) support metrics-only mode.
No run IDs, step IDs, inputs, outputs or exception text are exported.
Duration includes the local database and callback; no token/cost estimates
are invented.

## Reproduce locally

```sh
python examples/agent_checkpoint.py order.sqlite3
python examples/agent_checkpoint.py order.sqlite3 --recover
```

The example uses simulated customer support tools and deliberately fails at
classification during its first invocation. The second invocation reuses the
saved retrieval, retries the failed classification, then writes a simulated
ticket update. A third run reuses all steps. No provider is called.
