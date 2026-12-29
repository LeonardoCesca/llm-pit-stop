# Changelog

## 0.6.2 (unreleased)

- Add opt-in, request-scoped OpenAI background and vLLM async engine cancellation hooks.
- Record cancellation attempt duration separately from local cleanup. Keep existing hook and report contracts.
- Include an offline example and mock SDK transport tests. No new mandatory dependency.

## 0.6.1

- Run async agent checkpoint claims and writes off the event loop. Preserve committed results during cancellation and avoid executing callbacks after a cancelled claim.
- Require reconciliation if a callback returned but its result could not be serialized or committed. Fail closed when attempt history is inconsistent.
- Allow metadata and completed-result reads without taking a SQLite write reservation.
- Queue same-database async I/O before executor dispatch, avoiding redundant competing SQLite writers. Cancel queued claims without creating an attempt; retain durable in-flight completion and FULL synchronization.
- Add regression coverage for cancellation races, ambiguous writes and remote-cancellation outcomes, plus a paired offline release benchmark and macOS CI coverage.

## 0.6.0

- Add durable SQLite checkpoints for synchronous and asynchronous agent steps and tool calls.
- Reuse completed JSON results across processes, bind checkpoints to workflow versions and input fingerprints, and expose execution metadata and attempt history.
- Block uncertain operations until explicit reconciliation; support opt-in retry of safe failed steps with stable idempotency keys.
- Instrument step outcomes, cache hits, retries and duration via optional OpenTelemetry. Include an offline recovery demonstration.

## 0.5.0

- Support metrics-only operation with `Telemetry(traces=False)`. Batch final span attributes, avoid full telemetry-only report construction and skip evaluator spans for non-recording parents.
- Compare parent-based sampling rates and verify observed trace counts independently from latency measurements.

- Add optional OpenTelemetry API instrumentation for guards, manual sessions, semantic decisions, recording, replay and Python benchmarks.
- Include a synthetic order demo, paired overhead benchmark and local Collector, Prometheus, Grafana and Jaeger configuration.

## 0.4.1

- Record text streams once and replay their original nonempty chunks offline, instantly or at a selected speed. Support synchronous and asynchronous consumers.
- Opt into Breakpoint recording, inspect partial sessions, save JSON and step through chunks with the CLI.
- Add an offline demo comparing two stop rules against a single capture.

## 0.4.0

- Add Benchmark.run for Python rules, durable per-case checkpoints, explicit retries for uncertain outcomes, atomic report output and offline report comparison.

- Benchmark labeled JSON and JSONL data from the CLI with local markers, saved scores or opt-in Jev. Export metrics, rescore offline and enforce an F1 floor.

## 0.3.1

- Document the reproducible deadline benchmark and publish its offline results in the repository.
- Add a checkout-only benchmark harness with frozen bilingual fixtures, replay, and isolated wheel measurements.
- Run the offline benchmark in CI on Windows and Linux.

## 0.3.0

- Add `Guard.semantic` for async line and JSON Lines evaluation with a caller-owned decision engine.
- Add shadow and enforce modes, explicit pause resolution, and separate evaluator usage and coverage reports.
- Support TypeSafe AI Jev through an optional HTTP client, with bounded requests, privacy hooks and a one-call smoke command.
- Add an offline semantic demonstration and a bilingual synthetic evaluation corpus.
- Translate the primary documentation and demonstration output to English.

## 0.2.0

- `Guard.text` interrompe streams por marcadores literais ou palavras Unicode e preserva o texto aprovado.
- `Guard.jsonl` valida objetos JSON Lines e aplica regras locais em ordem. Pode pausar, cancelar ou entregar cada registro.
- Sessões síncronas e assíncronas compartilham o mesmo motor. Adaptadores existentes podem usar `wrap_adapter`.
- Relatórios e eventos registram decisões, índices e resultados de limpeza. O histórico de registros é opcional e limitado por bytes.
- `python -m llm_pit_stop.guard_demo` compara leituras e entregas offline. A API `Breakpoint` continua atendendo ao fluxo de pausa manual.

## 0.1.0

- Primeira versão no PyPI com pausa manual, recuperação de resposta parcial e adaptadores de streaming.
