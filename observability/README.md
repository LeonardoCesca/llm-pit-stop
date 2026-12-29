# OpenTelemetry for Python streams

Install from the repository root with Python 3.11–3.14. The runtime extra installs only the API. Applications configure providers, sampling, export and shutdown. With no SDK installed the API uses no-op providers. Omit telemetry entirely to skip instrument creation.

```sh
python -m pip install ".[otel]" "opentelemetry-sdk>=1.28,<2"
python -m examples.otel_demo
```

The example uses local data, a synthetic shadow evaluator and console exporters. Reported evaluator tokens are simulated. No generator or Jev account is required. To integrate with providers your application already configured, create one Telemetry instance and reuse it.

```python
from llm_pit_stop import Guard, Recording
from llm_pit_stop.otel import Telemetry

otel = Telemetry()
saved = Recording.capture(["Order sent.", "\\nID: 42"], telemetry=otel)
guard = Guard.text(stop_at="\\nID:", telemetry=otel)
with guard.wrap(saved.replay(telemetry=otel)) as session:
    print("".join(session))
```

For explicit dependency injection use `Telemetry(tracer_provider=tp, meter_provider=mp)`. No exporter is selected by the package. Use batch export and scope credentials to the host application.

## Contract

Pass `telemetry=otel` to Guard, Guard.text, Guard.jsonl, Guard.semantic, Breakpoint, Recording.capture/acapture, Recording.replay/areplay and Benchmark.run/compare. CLI runs have no automatic exporter. A guard and its source opt in independently. Close partially consumed iterators and use with or async with on guard sessions. Unclosed sessions can leave active gauges and spans open.

Trace and metric names use the prefix `llm_pit_stop.`. A session span starts at wrap or Breakpoint.start, inherits the active application parent and ends after guard cleanup or when manual capture stops. Pausing a Guard adds an event. Manual Breakpoint pause ends capture. Policy cancellation and benchmark FAIL are normal outcomes. Operational errors set ERROR. An attempted semantic assessment creates one child span from the measured evaluator interval. It records recommended and applied actions, including shadow decisions. No span per chunk. No implicit context remains attached while the consumer runs. A replay and its guard share the ambient request as siblings. Use an application span around related work as in the demo.

| Instruments | Semantics |
| --- | --- |
| sessions, sessions.active, session.duration | Starts, active balance, wall time in seconds including consumer waits and pauses |
| chunks, pauses, interruptions, remote_cancellations | Chunks read at termination, pause events, cancelled sessions by normalized reason, remote state on guard cancellation or error. UNSUPPORTED is not a remote success. |
| errors | Failures by operation |
| evaluator.calls, evaluator.errors, evaluator.duration | Attempts, unassessed attempts and measured seconds per call |
| evaluator.units, evaluator.violations, evaluator.tokens | Decision status, suggested semantic violations, available input/output counts by direction. Missing usage is omitted. |
| recordings, recording.size, replays, replay.duration | Capture outcomes, UTF-8 text bytes, playback outcomes and seconds including consumer delay |
| benchmarks, benchmark.cases, benchmark.duration | Runs and comparisons by method and state, dataset size per reported run, elapsed seconds |

Histograms use seconds or bytes. Active sessions use an up/down counter. Other instruments are cumulative counters. Configure explicit subsecond histogram buckets in the host SDK for fine-grained p95. The default SDK boundaries may be too coarse for fast local operations. The dashboard estimates cumulative p95 from buckets. Its counters reflect the current process lifetime. Run one long-lived app for continuous monitoring.

Guard attributes include guard type, state, action, normalized reason, optional marker index and available provider output count. Semantic sessions include mode and usage/coverage completeness. Never infer billing or saved tokens from interruptions. The package does not emit prompts, text, marker values, exception messages, rule names, model names, file paths, conversation IDs or raw reports. Unrecognized reasons map to OTHER. Recordings and benchmark artifacts themselves can hold sensitive information. Keep application resource attributes, other instrumentation, logs and exporter configuration under separate privacy controls.

## Local dashboard

Docker Compose runs the collector, Jaeger, Prometheus and Grafana. Run these shell commands at the repository root. The example binds published ports to loopback and permits anonymous Grafana viewing for local development only. Use an isolated demo environment. Keep the same environment variables for shutdown.

```sh
python -m pip install "opentelemetry-exporter-otlp-proto-http>=1.28,<2"
export GRAFANA_PASSWORD="$(python -c 'import secrets; print(secrets.token_urlsafe())')"
docker compose -f observability/compose.yaml up -d
export OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318
python -m examples.otel_demo --otlp
```

After the stack starts and Prometheus scrapes the collector, open [Grafana](http://localhost:3000/d/pit-stop) and [Jaeger](http://localhost:16686). Select service order-support and operation order.support. Inspect [Prometheus targets](http://localhost:9090/targets) if the dashboard is empty. Untriggered instruments such as errors can have no samples. The provisioned dashboard uses the Prometheus data source UID pit-prom and the collector's default name translation with unit and counter suffixes. Set the same UID or adapt it when importing dashboard.json elsewhere.

```sh
docker compose -f observability/compose.yaml down
```

## Performance

Run `python -m examples.otel_overhead`. This microbenchmark alternates the order of paired batches with telemetry disabled and enabled, reusing guards and providers. It excludes two warmup rounds, then reports medians of 30 batches of eight sessions each. Every session processes in-memory text. Tracing samples all spans, batches them into a discard exporter and records metrics in memory. Measure your production exporter and traffic separately.
