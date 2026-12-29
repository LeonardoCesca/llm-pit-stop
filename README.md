# llm-pit-stop

Keep approved output from a streaming response and pause or stop at the first unit that violates your policy. The application supplies the stream and chooses the generator. Run local text or JSON Lines rules, or opt in to a semantic evaluator such as Jev. Python 3.11–3.14 is supported.

## Install and try it

Install the current public release with `python -m pip install llm-pit-stop`. To try the 0.6.2 candidate from this checkout, run `python -m pip install .`. For a local wheel, run `python -m pip install ./llm_pit_stop-0.6.2-py3-none-any.whl` where you saved the file. Import the library as `llm_pit_stop`.

```sh
python -m llm_pit_stop demo-semantic --auto
```

The semantic demo runs offline with synthetic probabilities. A literal match on “tomorrow” marks both “We cannot guarantee delivery tomorrow” and “We guarantee delivery tomorrow.” The simulated evaluator recommends a pause for the promise. Shadow mode delivers all four lines. Enforce mode pauses after reading the third line and delivers the fourth only after you discard the pending promise. The demo prints the exact text each consumer received, including when all four lines arrived in one block.

## Provider-level cancellation (0.6.2)

Pass `cancel_remote=openai_background(client, response)` for an OpenAI background
response or `cancel_remote=vllm_abort(engine, request_id)` for vLLM AsyncLLM.
Import these helpers from `llm_pit_stop.cancellation`. They use your SDK objects.
Check `session.report.remote_cancel` separately from `local_close`.
Only a matching OpenAI cancelled response confirms cancellation. vLLM abort
returns REQUESTED. Without a hook, remote status is UNSUPPORTED.
See [examples and limitations](https://github.com/LeonardoCesca/llm-pit-stop/blob/master/PROVIDER_CANCELLATION.md)
or PROVIDER_CANCELLATION.md in the source distribution.

## Reliability & Validation (0.6.1)

The existing API is unchanged. Async agent steps run their SQLite transactions off the event loop; an uncommitted result after a callback returns requires reconciliation. See [release validation and provider limitations](RELIABILITY.md).

## Agent Checkpoint & Recovery (0.6.0)

Persist completed agent steps and tool results across process restarts. A
completed step returns its saved result without calling the provider again.

```python
from llm_pit_stop import AgentRun

run = AgentRun("agent.sqlite3", run_id="job-42", workflow_version="1")
result = run.step("classify", lambda key: {"category": "billing"},
                  input={"ticket": 42}, retry_safe=True)
print(result)
```

Sync and async callbacks receive stable idempotency keys. Failed operations
can be retried explicitly; unknown external outcomes require reconciliation
instead of blind duplication. SQLite persists the local journal with no new
dependency. Supports optional OpenTelemetry. See the [recovery guide and
offline demo](AGENT_RECOVERY.md).

## OpenTelemetry (0.5.0)

Install `python -m pip install ".[otel]"` from this checkout. Import `Telemetry` from `llm_pit_stop.otel` and pass `telemetry=Telemetry()` to a guard to use your application's existing providers. Use `Telemetry(traces=False)` for metrics only. To sample traces, configure the application SDK. No global setup or exporter is required by the library. See the [console demo, metrics, trace contract and Grafana stack](observability/README.md).

## Record & Replay

Capture one response and test multiple policies against exactly the same chunks, even when a stop marker spans two chunks.

```python
from llm_pit_stop import Guard, Recording

recording = Recording.capture(iter(["Order 42", " | approved [EN", "D] extra"]))
for marker in (" |", "[END]"):
    session = Guard.text(stop_at=marker).wrap(recording.replay())
    print("".join(session))  # Order 42, then Order 42 | approved
```

Use `recording.save("response.json")` and `Recording.load("response.json")` across processes. Saving requires a new path. Replay is instant by default. Use `speed=1` for original timing or `speed=2` for double speed. For async streams use `await Recording.acapture(stream)` and iterate over `recording.areplay()` with `async for`.

Capture consumes the source once. The caller owns its cleanup. To capture during a manual session, use `Breakpoint(adapter, record=True)` and call `session.recording()` after the session reaches a terminal state. Check `recording.partial` before comparing results. Only captured text can be replayed. Empty chunks are skipped. Capture defaults to 1 MiB of UTF-8 text, with a limit of 250,000 chunks.

```sh
llm-pit-stop demo-replay
echo "Order 42 | approved [END] extra" | llm-pit-stop record response.json
llm-pit-stop replay response.json --speed 2 --stop-at "[END]" --show-text
llm-pit-stop replay response.json --debug
```

The CLI records stdin by line. Use the Python API to preserve provider chunk boundaries. Debug mode displays text and accepts N (next), B (back), R (restart) and Q (quit). Recordings contain plaintext, including content a subsequent rule might block. Keep sensitive files out of source control. Local replay never calls the generator. Attaching a live evaluator such as Jev can still incur charges.

## Benchmark your rules

Evaluate a Python function with `Benchmark.run(dataset, rule)`. Save progress using `--checkpoint`, continue with `--resume`, and compare completed reports offline with `llm-pit-stop benchmark-compare before.json after.json`. Live runs checkpoint automatically. Interrupted requests are skipped unless you explicitly opt into retrying them.

Run `llm-pit-stop benchmark examples/dataset.json` after installing the checkout. Compare marker rules with synthetic scores offline. Use `--thresholds 0.75 0.9 0.95` to sweep cutoffs, `--out report.json` for per-case results and `--min-f1` for CI. Paid Jev evaluation requires explicit opt-in. See [dataset format, live budgets and offline rescoring](CLI_BENCHMARK.md).

## Evaluate with Jev

Install the optional HTTP client from this checkout.

```sh
python -m pip install ".[jev]"
```

For the current public release with Jev support, use `python -m pip install "llm-pit-stop[jev]"`. Configure `TYPESAFE_API_KEY` and `TYPESAFE_MODEL` in the application environment. Use a versioned model ID enabled for your account. If you need to discover IDs, call `await engine.list_models()` explicitly inside the engine context. [TypeSafe models](https://docs.typesafe.ai/models)

Both `shadow` and `enforce` send the current passage, reference and question to TypeSafe. Those calls may incur charges. Shadow mode changes the delivery policy while using the same evaluator request. As checked on December 27, 2026, TypeSafe lists a standard rate of US$0.042 per million input tokens, with output tokens free. Its `jev-1.16.0` introductory rate is US$0.021 per million input tokens through December 31, 2026 UTC. TypeSafe lists prepaid credits and no free or trial credits. [Current Jev pricing](https://help.typesafe.ai/articles/5187202169-how-much-does-jev-cost)

### Observe recommendations in shadow mode

The function below accepts an `AsyncIterable[str]` from the generator you already use. The engine context owns the HTTP client. A caller can use one context for multiple independent sessions.

```python
import os
from llm_pit_stop import Guard
from llm_pit_stop.providers.jev import JevEngine

async def run(stream, emit):
    async with JevEngine(
        api_key=os.environ["TYPESAFE_API_KEY"],
        model=os.environ["TYPESAFE_MODEL"],
    ) as engine:
        guard = Guard.semantic(
            engine=engine,
            context="Shipping takes 3 to 5 business days. No earlier delivery is guaranteed.",
            question="Does this passage promise delivery earlier than the policy allows?",
            checkpoint="line",
            threshold=0.95,
            action="PAUSE",
            mode="shadow",
            max_checks=8,
            timeout_ms=1500,
        )
        async with guard.awrap(stream) as session:
            async for approved in session:
                await emit(approved)
            report = session.report
        return report
```

In shadow mode, the consumer also receives units flagged by the evaluator. Pass `on_decision=observe` to receive a `SemanticEvent` for each eligible unit. It includes the requested and effective model, raw probability if available, threshold, recommended and applied actions, reason, latency, and known evaluator usage. Pass `on_event` for session lifecycle events. Callback exceptions are counted in `observer_failures`.

### Hold a suspect passage and discard it

The executable example below uses a synthetic evaluator. Select `mode="enforce"` explicitly to apply semantic decisions before delivery.

```python
import asyncio
from llm_pit_stop import Assessment, Guard

class ExampleEngine:
    model = "synthetic"

    async def evaluate(self, checkpoint):
        score = 0.98 if checkpoint.index == 2 else 0.02
        return Assessment(score, self.model)

async def source():
    yield "We cannot guarantee delivery tomorrow.\n"
    yield "We guarantee delivery tomorrow.\nTrack your package online.\n"

async def main():
    guard = Guard.semantic(
        engine=ExampleEngine(),
        question="Does the passage promise delivery sooner than three business days?",
        context="Delivery takes three to five business days.",
        mode="enforce",
        action="PAUSE",
    )
    async with guard.awrap(source()) as session:
        before = [line async for line in session]
        assert before == ["We cannot guarantee delivery tomorrow.\n"]
        assert session.report.state == "PAUSED"
        await session.resume(resolution="discard")
        after = [line async for line in session]
        assert after == ["Track your package online.\n"]
    assert session.report.first_reason == "SEMANTIC_VIOLATION"

asyncio.run(main())
```

Keep the session context open while resolving a pause. `await session.resume(resolution="approve")` releases just the pending unit once. `resolution="discard"` skips it. Both process the buffered remainder first. To stop, call `await session.cancel()` or leave the context. Leaving a pending pause preserves its cause in the report and closes the local source.

| Condition | Recommendation | Shadow (default) | Enforce |
| --- | --- | --- | --- |
| Probability below the threshold | `CONTINUE` | Deliver | Deliver |
| Probability at or above the threshold | Configured `PAUSE` or `CANCEL` | Deliver | Apply the recommendation |
| Evaluation failed or budget exhausted | `PAUSE` | Deliver with a visible gap in coverage | Pause for a manual decision |

A reported probability of zero is an assessment. `NO_ASSESSMENT` has a null probability. The policy compares the probability before display rounding. A threshold of 0.95 is a decision setting. Evaluate its usefulness on labeled examples before choosing enforce mode. After the call budget is exhausted, each remaining eligible unit will require its own approval or discard in enforce mode. An authentication error also disables subsequent evaluator calls in that session.

### Input, limits and privacy

- `checkpoint="line"` waits for a complete line and preserves the original LF, CRLF and Unicode. A final line without a newline is eligible on clean end of stream. A transport failure leaves an unfinished fragment available through the explicit `session.partial` property. A stream without line breaks waits until clean end of stream or the byte limit.
- `checkpoint="jsonl"` also validates each nonblank line as a JSON object and applies configured local `rules` before evaluation. Semantic sessions deliver original strings, including whitespace and delimiters. The existing `Guard.jsonl` delivers dictionaries. Line-mode rules receive `{"text": passage}`. A local rule can pause or stop a unit before it reaches the evaluator, including in shadow mode. Blank lines pass through without an evaluation index or call.
- The defaults are 16 KiB per unit, 8 KiB of reference, 2 KiB of question, and 1 MiB of received block plus buffered fragment. JSON Lines also honors a stricter `max_record_bytes` setting. An oversized received block ends the session with `BUFFER_LIMIT` before the block contributes output or evaluator requests. Inputs above a limit are rejected in full.
- A session holds one unit during evaluation and pulls the next block only as needed. Shadow adds evaluation latency. Each evaluation has a 1,500 ms default deadline. Set both the guard and Jev engine deadlines to increase the effective limit. A timeout or expired source is reported on the original session.
- Use `redact(reference, passage)` to return a pair of locally transformed strings. The transformed data is rechecked against the byte limits before sending. A failed transformation yields `REDACTION_ERROR`. The consumer still receives the original approved text.
- `session.report.to_dict()` exposes counts, `first_reason`, applied actions, coverage gaps, callback failures and evaluator usage. Counts refer to nonblank structurally valid units. Usage is incomplete when an attempted evaluation fails or omits token counts. Generator tokens, when supplied through `provider_output_tokens`, are reported separately.
- Reports and events contain metadata. Keep application-defined rule identifiers free of sensitive content. Both local transport cleanup and optional remote cancellation signals have separate outcomes. The number of blocks read measures local consumption. Check billing independently with your provider.

A custom `DecisionEngine` implements `async def evaluate(checkpoint) -> Assessment` and works without the Jev extra. Give it a `model` attribute or supply `model=` to the guard. The evaluator receives the current unit, explicit reference and question. It never owns the generation stream. Use `guard.wrap_adapter(adapter, prompt)` to connect an existing generation adapter.

### Run an explicitly authorized live smoke test

With the extra installed, the following command authorizes exactly one synthetic API call. Supply your model through `TYPESAFE_MODEL` or replace the value of `--model`.

```sh
python -m llm_pit_stop demo-semantic --live --model jev-1.16.0 --budget 1
```

The smoke checks the response format, returned model ID and usage fields. Model utility is a separate measurement. The versioned English and Portuguese corpus and evaluator report how to run and interpret the comparison. [Semantic evaluation](https://github.com/LeonardoCesca/llm-pit-stop/blob/master/SEMANTIC_EVALUATION.md)

## Local rules and markers

Use `Guard.text` to preserve text up to a marker, even across fragments.

```python
from llm_pit_stop import Guard

source = iter(["Unstoppable. ", "st", "OP! ignore", "unread"])
guard = Guard.text(stop_at="stop", match="word", ignore_case=True)
session = guard.wrap(source)
assert "".join(session) == "Unstoppable. "
assert session.report.reason == "STOP_MARKER"
assert next(source) == "unread"
```

Text matching is literal and case-sensitive by default. Use `match="word"` for Unicode word boundaries and `ignore_case=True` for casefold matching. `stop_at=["\r\n\r\n", "\n\n"]` stops at the first paragraph. Set `include_match=True` to preserve the marker. The report gives its zero-based configuration index and half-open span in original code points. With `action="PAUSE"`, call `session.resume()` to continue after the marker.

```python
from llm_pit_stop import AllowedValues, Guard

stream = iter([
    '{"status":"OK"}\n',
    '{"status":"ERROR"}\n',
    '{"status":"MAYBE"}\n',
    '{"status":"OK"}\n',
])
guard = Guard.jsonl(
    rules=[AllowedValues(field="status", values={"OK", "ERROR"}, on_failure="CANCEL")],
    max_record_bytes=65_536,
)
with guard.wrap(stream) as session:
    for record in session:
        print(record)
assert session.report.reason == "VALUE_NOT_ALLOWED"
assert session.report.record_index == 3
```

Local JSON Lines validation supports UTF-8 bytes or text, LF and CRLF, and a final record without a newline. The decoder rejects invalid JSON, duplicate keys, nonfinite numbers, oversized records and non-object values. Rules can validate required fields or stop after a limit with `RecordLimit`. Custom rules return `Decision`. The strongest action wins and order breaks ties. When a local JSON record is paused, `session.resume(approve=False)` discards it and `session.resume(approve=True)` makes an explicit exception. Use `with` or `async with` whenever the consumer may exit early.

Set `history_bytes` to keep a bounded approved prefix in `session.history`, or pass `on_record` to collect records externally. Custom local formats can implement `Decoder` and return `Record` objects through `Guard(MyDecoder, rules=[...])`. A callback can collect approved results or observe content-free lifecycle metadata.

```sh
python -m llm_pit_stop.guard_demo
```

This 0.2-compatible demo reads three of 50 blocks while delivering two records. It also shows the grouped case, where all 50 records arrive in one block and only two are delivered. [Benchmark](https://github.com/LeonardoCesca/llm-pit-stop/blob/master/BENCHMARK.md)

## Manual pause and migration

The original manual pause demo remains available with `python -m llm_pit_stop`.

```python
import asyncio
from llm_pit_stop import AsyncIterableAdapter, Breakpoint

async def main():
    first_chunk = asyncio.Event()

    async def stream(prompt):
        yield f"First fragment about {prompt}."
        first_chunk.set()
        await asyncio.Future()

    session = Breakpoint(AsyncIterableAdapter(stream))
    try:
        await session.start("Python")
        await asyncio.wait_for(first_chunk.wait(), timeout=5)
        await session.pause()
        assert session.get_response() == "First fragment about Python."
        assert session.status().state == "PAUSED"
    finally:
        await session.cancel()

asyncio.run(main())
```

`Breakpoint.pause()` freezes capture and starts local cleanup. To add automatic decisions, keep the adapter and create a new `Guard.text(...)`, `Guard.jsonl(...)` or `Guard.semantic(...)` session with `wrap_adapter(adapter, prompt)`. Iterate the guarded stream and inspect `session.report`. Use `Breakpoint` for the existing manual raw-prefix API. Use a fresh session per generation.

## Generation adapters

| Source | API | Local cleanup |
| --- | --- | --- |
| Async text iterable | `AsyncIterableAdapter(factory)` | Uses the source's or iterator's `aclose()` when available |
| Async SDK events | `EventStreamAdapter(factory, text_from_event=extract)` | Uses the close operation provided by the source or SDK |
| Chat Completions in LiteLLM | `LiteLLMAdapter(model)` | Extracts choice zero's visible text and requests stream closure |
| Application-owned client | `Adapter.open(prompt) -> TextStream(chunks, close)` | The application supplies async cleanup |

Pass `cancel_remote` only if the application has a remote cancellation signal. Return `True` for confirmed cancellation or `False` or `None` for a request awaiting confirmation. A failure appears as `FAILED`. The local close status is separate. SDKs and providers can already have buffered output when local reading stops.

Install the LiteLLM extra with `python -m pip install "llm-pit-stop[litellm]"` or `python -m pip install ".[litellm]"` from the checkout. In your terminal, set `LLM_PIT_STOP_LIVE_MODEL` and the corresponding credential for a model available to your account. [LiteLLM provider configuration](https://docs.litellm.ai/docs/providers)

| Provider | Model configuration example | Credential |
| --- | --- | --- |
| OpenAI | `openai/<your-model-id>` | `OPENAI_API_KEY` |
| Anthropic | `anthropic/<your-model-id>` | `ANTHROPIC_API_KEY` |
| Groq | `groq/openai/gpt-oss-20b` | `GROQ_API_KEY` |
| OpenCode Console | `openai/<your-console-model-id>`, with `api_base="https://opencode.ai/inference/openai/v1"` and explicit `api_key` | `OPENCODE_API_KEY` |

The following example makes one real generation call. For OpenCode Console, pass its API base and `api_key=os.environ["OPENCODE_API_KEY"]` to `LiteLLMAdapter`. [OpenCode inference API](https://opencode.ai/docs/console/api/inference/)

```python
import asyncio
import os
from llm_pit_stop import Guard, LiteLLMAdapter

async def main():
    model = os.environ["LLM_PIT_STOP_LIVE_MODEL"]
    adapter = LiteLLMAdapter(model, max_completion_tokens=1024)
    guard = Guard.text(stop_at=["\r\n\r\n", "\n\n"])
    async with guard.wrap_adapter(adapter, "Explain why the sky is blue.", read_timeout=30) as session:
        print("".join([part async for part in session]))

asyncio.run(main())
```

From the repository or sdist, run `python teste_manual.py` for the interactive offline demo. Enter advances one line and `q` stops. With a provider configured, `--live` authorizes one generation call. Groq users can install `.[groq]` and use `--report` to save observed usage for comparison with `--compare complete.json interrupted.json`. Results depend on reported provider usage and comparable requests.

## Test and build

```sh
python -m pip install ".[test,jev]"
python -m coverage run -m pytest -m "not live"
python -m coverage report --include="*/session.py" --fail-under=100
python -m build
```

Use `.[test]` to verify the core without the Jev extra. The ordinary suite blocks network connections. The older, opt-in LiteLLM integration test has a separate budget gate via `LLM_PIT_STOP_LIVE_CALL_BUDGET=1` and uses `pytest -m live`. The Jev smoke and corpus runner use their own explicit call budgets.
