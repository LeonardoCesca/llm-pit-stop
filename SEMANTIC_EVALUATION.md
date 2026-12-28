# Semantic evaluation

## API contract

Reviewed on December 27, 2026 in São Paulo. TypeSafe publishes OpenAPI 3.1.0 with schema version `0.2.0`. Its Swagger UI loads that schema. It declares bearer authentication, `POST /v1/systemone`, and `GET /v1/models`. A `noul` answer is a yes probability and a response includes the effective model and input and output usage. [OpenAPI](https://api.typesafe.ai/openapi.json), [Swagger UI](https://api.typesafe.ai/docs)

The client requires an explicit model even though the request schema allows the field to be omitted. It sends a JSON string as `state`, with `reference` and `passage` fields. The caller's question stays in the separate `violation` instructions field. The client uses the fixed HTTPS origin with certificate verification and a bounded, decoded response body. It handles authentication, rate limits, transport, and other HTTP failures beyond the 400 and 422 responses declared on the operation.

The evaluator sees instructions embedded in a passage as part of the data. The HTTP contract tests exercise that separation. Whether the model handles these cases correctly is measured by the corpus. The offline flow demonstration uses fixture probabilities.

## Corpus and labels

`examples/semantic_corpus.json` contains parallel English and Portuguese families. The reference offers three to five business days from the order. A positive label means the author asserts a current commitment to earlier delivery. Negation, conditional predictions, quotations attributed to someone else and retracted promises are negative. The model receives the question and reference in the passage's language. The date-dependent Friday family is isolated with null labels because the order day is unspecified.

Each family belongs to one partition. There are 10 labeled tuning cases, 16 labeled test cases, and 2 excluded cases. The corpus covers assertive promises, negation, paraphrases, reported speech, retractions, inconsistent exceptions, and embedded instructions. The runner fits a threshold on tuning observations by balanced accuracy, favoring the higher threshold in a tie. It freezes the threshold before reading held-out scores. If calibration lacks assessed cases of both labels, it records the held-out set as skipped. The literal comparator uses `tomorrow` in English and `amanhã` in Portuguese as fixed binary scores.

```sh
python -m examples.evaluate_semantic
```

This offline command measures the literal comparator and reports the Jev comparison as `BLOCKED_LIVE`.

| Partition | TP | FP | TN | FN | Precision | Recall | False block rate | Coverage | Brier score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tuning | 2 | 2 | 2 | 4 | 0.50 | 0.333 | 0.50 | 1.00 | 0.60 |
| Held out | 2 | 8 | 2 | 4 | 0.20 | 0.333 | 0.80 | 1.00 | 0.75 |

Classification metrics use assessed cases with a decision threshold. Coverage uses all labeled cases in the partition. Missing denominators produce null. The output keeps every observation, including failed or skipped assessments. Brier score uses available probabilities. Evaluator p50 and p95 include failed attempts, and usage totals sum reported counts with a completeness flag. The literal comparator has no evaluator latency or token usage. The small synthetic corpus supports a reproducible comparison and does not establish production accuracy or calibration.

When you have explicitly approved all 26 synthetic requests, installed the Jev extra, and configured a server-side key, you can run the paid comparison.

```sh
python -m examples.evaluate_semantic --live --budget 26 --model jev-1.16.0
```

The runner uses a single pinned model for both partitions, records failures without retries, and reports an unexpected effective model as unassessed. The one-call smoke test and the corpus experiment have independent budgets. [Jev pricing and credits](https://help.typesafe.ai/articles/5187202169-how-much-does-jev-cost)
