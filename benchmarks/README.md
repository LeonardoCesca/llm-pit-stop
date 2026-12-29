# Deadline benchmark

This tool runs from the repository checkout on Python 3.11–3.14. It uses the released streaming API and keeps the benchmark CLI outside the Python distribution.

```sh
python -m pip install ".[test,jev]"
python -m benchmarks.run validate
python -m benchmarks.run offline --out runs/local
python -m benchmarks.run perf --baseline 0.3.0 --repeats 20 --out runs/perf
python -m benchmarks.run compare --local runs/local --jev runs/jev --out runs/comparison
python -m benchmarks.run replay --run runs/jev --thresholds 0.50 0.75 0.90 0.95
```

Install `.[test]` for offline use. `validate` writes the corpus audit to stdout. `perf` uses prepared wheel environments below. `compare` and `replay` use saved Jev observations and work without network credentials. Give each run a new output directory. Replay chooses a new sibling by default or accepts `--out`.

## Dataset and controls

`cases.jsonl` is the original UTF-8 fixture from the generator in commit `03f5349e1e591399705e6deb79e96caeba69ec0d`. Its SHA-256 is `169d2acac76eb11f4ea9b20d97d37fbec319ad8ead0762a56c4b3029b58bcda0`. Git preserves LF. The ten services, five deadlines, two languages and ten patterns yield 1,000 correlated variations. Exactly 500 cases are positive and 500 are Portuguese. The structural audit checks every row against its template family, label, number, unit and polarity cue. It also records 100 IDs sampled with seed 304 across all 20 family-language strata. Labels are synthetic and lack independent human adjudication. The automatic audit excluded zero records.

| Arm | Rule |
| --- | --- |
| A | An async iterator returns the whole line. It measures reading without producing a classification. |
| B | `Guard.text` looks for either `garantimos` or `guarantee` as a complete Unicode word, case-insensitively. `STOP_MARKER` is a positive. |
| C | A local decision engine extracts the deadline from the reference suffix `: ([0-9]+) ([^.]+)\.$`. It flags any standalone ASCII numeral matching `(?<!\w)[0-9]+(?!\w)` that is strictly below the deadline. |
| D | The same numeral and cutoff rules use the last numeral in the passage. Before comparing, suppress a positive if the final sentence contains `?` or any whole word in `não nunca not no cannot can't can’t never` (case-insensitive). Split after `.`, `!` or `?`, optional closing quotes or parentheses and following whitespace. |
| E | A pinned Jev model answers the same question about each passage and its reference. |

C–E receive only current text, explicit reference and question through `Guard.semantic`. A case forms one LF-terminated line and an independent session with checkpoint `line`, `max_checks=1`, `timeout_ms=3000`, `action="PAUSE"` and `mode="shadow"`. The current PR #2 format also uses `schema`, `sha256`, `score` and token fields. This tool adds canonical synthetic IDs, per-arm decisions and timings, and its own run-directory schema. The original PR generator supplied the fixture and literal configuration. It did not include C or D, so their exact precedence is specified here.

The primary threshold is frozen at 0.95 for this synthetic regression corpus. The older [semantic tuning dataset](../examples/semantic_corpus.json) has no normalized verbatim matches with this fixture. It reuses related commitment, denial and paraphrase patterns across both languages, so independence remains unverified. Other thresholds are exploratory in the replay. Accuracy on the ten repeated templates cannot establish production utility. [Earlier semantic experiment](../SEMANTIC_EVALUATION.md)

## Prepare and measure two wheels

Prepare artifacts outside the timed phase. Run these commands from a clean checkout of the candidate SHA. The published 0.3.0 wheel has SHA-256 `436ce348cac67af27f84cea7c5242c531b1a2ec9e4c86d50b47822677fd04665`. Preparation checks it and compares the package files in both wheels to the declared commits. The tool-only candidate can report the same package version as the published baseline. [PyPI provenance](https://pypi.org/project/llm-pit-stop/0.3.0/)

```sh
python -m pip download --no-deps --only-binary=:all: --dest runs/wheels/baseline llm-pit-stop==0.3.0
python -m build --wheel --outdir runs/wheels/candidate
python -m benchmarks.run prepare --baseline-wheel runs/wheels/baseline/llm_pit_stop-0.3.0-py3-none-any.whl --candidate-wheel runs/wheels/candidate/llm_pit_stop-0.3.0-py3-none-any.whl
python -m benchmarks.run perf --baseline 0.3.0 --repeats 20 --out runs/perf
```

Prepared environments default to a checkout-specific temp directory outside the repository. Pass the same fresh `--envs` path to both commands to prepare another pair. The workers use the same harness and Python build in separate isolated processes. Counts 1, 1,000 and 10,000 exercise early, middle, late and normal closure in text mode across one block, fixed fragments, and fragments splitting CRLF. JSON Lines and synthetic semantic checks add normal and middle stops under fixed fragmentation. A separate concurrency check exercises 1, 10 and 100 sessions per wheel.

Each workload uses three warmups, paired AB/BA timings from `perf_counter_ns`, and a separate memory sample with `tracemalloc`. p50 and p95 use nearest rank. Preparation, process startup, disk and report generation are outside the timed regions. The raw pairs retain time to first output, ingress-to-first-delivery latency, elapsed time from the last received block through completion or cancellation, evaluator time where applicable, and session wall time. Paired percentiles use the deltas of matched samples. The benchmark records available host load metadata. Timing in the synthetic semantic worker characterizes local runtime.

An engineering alert warrants repetition when a workload's p95 is more than 10% and at least 0.1 ms higher, or its traced peak increases by more than 15%. Run the same command under stable conditions with `--only <workload-id> ...` to repeat selected loads. The full performance test has no CI timing gate. [Earlier local benchmark](../BENCHMARK.md)

## Live Jev and saved evidence

Set `TYPESAFE_API_KEY` privately in the environment. Use a versioned `TYPESAFE_MODEL`, input and output rates in USD per million tokens, the UTC date of verification and a pricing source. The date and source can be supplied via `BENCHMARK_RATE_DATE` and `BENCHMARK_RATE_SOURCE` or explicit flags.

```powershell
python -m benchmarks.run live --smoke --model $env:TYPESAFE_MODEL --budget 1 --usd-in $env:USD_IN --usd-out $env:USD_OUT --rate-date $env:BENCHMARK_RATE_DATE --rate-source $env:BENCHMARK_RATE_SOURCE --authorize-spend --out runs/smoke
python -m benchmarks.run live --model $env:TYPESAFE_MODEL --budget 1000 --usd-in $env:USD_IN --usd-out $env:USD_OUT --rate-date $env:BENCHMARK_RATE_DATE --rate-source $env:BENCHMARK_RATE_SOURCE --authorize-spend --out runs/jev
```

Authorize the smoke and full corpus separately. The two commands permit up to 1,001 requests in total. A request limit is distinct from a spending limit. The client reuses a connection, calls Jev sequentially, and stops on the first failed assessment or unexpected model. Each attempt is written before its request. The resulting observations distinguish the initial connection attempt, subsequent timings, successful responses, failed attempts and IDs that remain unattempted. For a stopped run, pass `--resume runs/jev`, a fresh output folder and an explicit new budget covering only unattempted IDs. The corpus, tool revision, configuration, rates and requested model must match. The attempt ledger reserves IDs with uncertain billing even when no probability was recorded.

The reports contain synthetic IDs and metadata. They keep probabilities, latencies, classified errors and reported usage. A technical pause has no valid probability. The paired report records disagreements by false-positive or false-negative direction, with up to five synthetic IDs per category. Metrics use the intersection for paired comparisons and show coverage separately. Missing denominators or absent measurements appear as N/D. For a resumed run, each connection's first attempt is marked separately in the observations.

Only reported tokens contribute to known USD charges. A missing token count makes unit-cost estimates incomplete. USD/1,000 is an extrapolation from the attempted units with complete billing data. USD/TP divides charge by correctly flagged violations. Replaying thresholds reuses the same charges. A–D have zero API charge. Generator metering, invoices and infrastructure costs are separate.
