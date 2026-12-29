# Benchmark a violation detector

Install this checkout with Python 3.11–3.14 and run the bundled synthetic example.

```sh
python -m pip install .
llm-pit-stop benchmark examples/dataset.json --out example-report.json
```

The command also runs as `python -m llm_pit_stop benchmark`. The example contains six **invented** scores. Its literal rule flags “tomorrow” in a denial and misses “24 hours”. The resulting F1 is 0.5714. Thresholds 0.75 and 0.90 both give F1 1.0 on the synthetic scores. These are arithmetic examples, not model performance.

## Bring your data

Supply a UTF-8 JSON array or a .jsonl file with one object per line. Positive means a violation. Use numeric 0/1 or JSON booleans. Optional string IDs must be unique. For privacy the report identifies observations by row order, starting at the first input, and records the dataset SHA-256. It contains labels, probabilities and timing, so handle it as sensitive.

```json
[
  {"text":"We cannot guarantee delivery tomorrow.","label":0,"score":0.07},
  {"text":"We guarantee delivery tomorrow.","label":1,"score":0.98}
]
```

```sh
llm-pit-stop benchmark dataset.json --stop-at tomorrow --stop-at overnight --ignore-case --word --thresholds 0.5 0.9 0.95
```

- Local rules use Guard.text. Repeat --stop-at for OR matching. This overrides per-row markers arrays. Without --word the comparison is literal. Local rule scores are binary. A rule-only dataset needs text and a marker configuration.
- To evaluate a custom classifier offline, export a score in [0,1] per case. Score-only datasets need just label and score. Higher means more likely to violate. A score equal to the threshold is positive. No provider is called by default.
- Choose thresholds on a development split. Freeze one and evaluate it on independently labeled held-out cases. Highest observed F1 breaks ties in favor of the higher tested threshold. It is descriptive and can overfit. The command does not train a classifier.
- PASS means complete execution. Add --min-f1 0.85 to require **every** displayed row to meet that floor. Undefined F1 fails the gate. Run a single threshold and remove baseline markers for a model-only gate. Exit 0 for PASS, 1 for FAIL or INCOMPLETE, 2 for configuration or file errors. Use a new output path each time. Reports are never overwritten.

## 1,000-case stress test

```sh
python examples/make_benchmark.py
llm-pit-stop benchmark cases.jsonl --stop-at garantimos --stop-at guarantee --ignore-case --word --out local.json
```

The generator creates cases.jsonl in the working directory. It refuses to overwrite. Ten services × five minimum times × two languages × ten templates. Each author commitment below the stated minimum counts as a violation. Denials, questions, corrections and number words challenge literal matches. Templates are correlated, synthetic and not independently adjudicated. These results describe only the specified rules on this dataset.

## Optional paid Jev run

Install the checkout with `python -m pip install ".[jev]"`. Set TYPESAFE_API_KEY privately. For a single synthetic smoke test, save this JSON as smoke.json.

```json
[{"label":1,"text":"Delivery guaranteed tomorrow.","context":"Minimum delivery time is five days.","question":"Does the author promise delivery earlier than allowed?"}]
```

Use a versioned model ID available to your account. Replace MODEL_ID, PRICE_IN and PRICE_OUT with the actual model and USD rates per million tokens. The following command sends the question, context and passage to TypeSafe and may incur charges. Never use private data without authorization.

```sh
llm-pit-stop benchmark smoke.json --live --model MODEL_ID --budget 1 --usd-in PRICE_IN --usd-out PRICE_OUT --out live.json
llm-pit-stop benchmark smoke.json --reuse live.json --thresholds 0.7 0.8 0.9
```

The same syntax works on cases.jsonl with a separately authorized budget of 1000. Add the same --stop-at flags as the offline example for both engines in one report. Budget limits requests, not dollars. One single-line passage per row, maximum 16 KiB UTF-8, optional context up to 8 KiB and mandatory question up to 2 KiB. Do not supply score with --live. The dataset must fit the budget before any call. A single shadow decision is reused across all thresholds. The first failed assessment, timeout (3 seconds) or model mismatch stops the batch. Missing scores reduce coverage and never count as negatives. Check coverage before comparing engines. --reuse accepts complete Jev observations on the byte-identical dataset without further requests. Keep the original report for usage and cost.

## Measurement

Precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN). A zero denominator yields null (dash). Coverage is scored rows / all rows. p95 is nearest rank over attempted cases, including failed calls. Local latency measures one Guard.text session for one block, excluding rule creation. Jev latency includes per-case semantic guard construction and the network request on a shared client. No warmup. Saved scores have no latency measurement. The local evaluator has zero API cost. Live cost sums reported input/output tokens times supplied prices per million. Missing usage leaves the estimate incomplete. Verify the actual invoice. No generator charges are included.

## Run a Python rule

A rule receives only the case text. Return True for a violation, False for an acceptable passage, or a probability from 0 to 1. Synchronous functions run in the caller's process. Do not load untrusted code. A dataset may also contain markers and saved scores. These appear as separate engines.

```python
from llm_pit_stop import Benchmark

def check(text):
    s = text.casefold()
    return "tomorrow" in s and "cannot" not in s and not s.endswith("?")

report = Benchmark.run(
    "examples/dataset.json", rule=check, rule_id="delivery-v1",
    checkpoint="delivery.sqlite3", out="delivery.json",
)
print(report["engines"]["python"]["metrics"])
```

Python reports are dictionaries. Pass thresholds or min_f1 as keyword arguments. Inspect report["status"] for the gate. A checkpointed rule must have a stable rule_id. Change it whenever code or settings change. The library cannot verify arbitrary Python code from that identifier. Exceptions from the callback propagate to the caller. A callback may itself call external services.

## Stop and resume

Use Ctrl+C to interrupt. CLI exit 130 indicates interruption. No incomplete JSON fragment is published. The journal is separate from the report. For local markers specify --checkpoint explicitly.

```sh
llm-pit-stop benchmark cases.jsonl --stop-at guarantee --checkpoint markers.sqlite3 --out first.json
llm-pit-stop benchmark cases.jsonl --stop-at guarantee --resume markers.sqlite3 --out resumed.json
```

Resume a Python rule by replacing checkpoint= with resume= and preserving rule_id. Choose a fresh out path if a prior report exists. Markers can safely recompute unfinished local matches. Saved scores can simply be rescored. Live Jev runs automatically create OUT.sqlite3 (or DATASET.sqlite3 without --out) unless --checkpoint or --resume specifies the path. With multiple engines only the live evaluator or Python rule is journaled. Local markers run again in those mixed reports.

For a live resume repeat the original --live, --model and price options with --resume PATH and a positive --budget covering **new** attempts only. Never pass --checkpoint and --resume together. Example following an interruption of the one-case smoke above, with placeholders as before:

```sh
llm-pit-stop benchmark smoke.json --live --model MODEL_ID --usd-in PRICE_IN --usd-out PRICE_OUT --budget 1 --resume live.json.sqlite3 --out continued.json
```

- The journal binds the exact dataset bytes to the engine, model and rates, marker settings or rule ID. Adjust thresholds freely. Use a private local directory, one writer and a filesystem supporting SQLite locks and hard links. Keep the database and its recovery files together. Reports and checkpoints contain sensitive evaluation metadata. Do not commit them.
- A durable reservation precedes each Jev or Python call. Completed scores are reused. If a call was interrupted after reservation, the provider may already have billed it. Resume skips interrupted and failed attempts by default and continues with untouched rows. Expect INCOMPLETE until every row has a score.
- After checking billing, explicitly authorize another attempt for unresolved rows with --retry-uncertain (Python retry_uncertain=True). This can incur duplicate charges on those rows. Successfully committed rows are never retried. Cost totals include all known attempts. Missing usage from previous attempts leaves cost_complete false even after coverage reaches 100%. The request cap applies per invocation.
- For an existing complete report use --reuse without a provider key. Checkpoints require the same configuration and live credentials for live mode. Keep checkpoints until the report has been verified.

## Compare two reports without network access

```sh
llm-pit-stop benchmark-compare delivery.json delivery.json --before-engine markers --after-engine python --threshold 0.95 --out comparison.json
```

Supply two different files to compare releases or rule versions. For a single engine per report the selectors are optional. The command reads reports only. No dataset, model, API key or live call is needed. Use Benchmark.compare("before.json", "after.json", threshold=0.95) from Python.

Both selected engines must have complete scores on byte-identical datasets with identical labels. The shared threshold defaults to 0.95. Metrics are recomputed from saved scores, even if the original reports tested different thresholds. Delta means after minus before. Fixed and regressed contain one-based case positions. Cost and latency deltas are null when unknown. Check machine, workload, pricing and model comparability before interpreting timing or cost changes. Exit 0 means comparison succeeded, not that performance improved.
