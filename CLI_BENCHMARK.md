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
