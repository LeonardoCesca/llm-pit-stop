# Provider-level cancellation (0.6.2)

## Contract

For each Guard session, bind a cancellation hook to exactly one active
generation owned by the application. The application supplies the client,
credentials, stream and ID. The library never discovers a request by model,
uses a global "last request", installs SDKs, or enables background mode.
Use a fresh hook and unique request ID per generation. Only bind hooks
to active requests you intend to stop, including when leaving a context
before the first read. Callback invocation is at most once per session.

| Integration | Required capability | Evidence |
| --- | --- | --- |
| OpenAI Responses | Background response, matching response ID, client supporting responses.cancel | CONFIRMED only on cancelled for the same ID |
| vLLM AsyncLLM | Engine object with awaitable abort, original application request ID | REQUESTED on normal return |
| Custom provider | Existing cancel_remote hook | True confirms, False or None means requested |
| No hook | Local close when available | UNSUPPORTED |

A terminal Guard cancellation (marker, JSON rule, enforced semantic decision,
manual cancellation, or early context exit) or session error attempts the hook
before closing locally. Successful completion and a still-open pause do not.
Cancelling while paused does. An error, timeout, malformed reply, ID mismatch
or a response already completed yields FAILED. For OpenAI, queued or in_progress
means REQUESTED. FAILED means cancellation could not be established and the
remote outcome may still be unknown. No automatic polling or retry.
GuardReport.local_close reports local cleanup separately. No hook means
UNSUPPORTED for this session, even if a provider has some other capability.

This applies to Guard and Guard.semantic sessions. Breakpoint.pause() remains
local. Recordings replay locally. Do not attach a live cancellation hook to a
replayed recording. Previously delivered output remains with the consumer.
Neither a disconnected socket nor a cancellation acknowledgement proves
token savings or billing changes.

## Async OpenAI Responses

Use an existing AsyncOpenAI client. This example starts a real, potentially
billable background stream when called. Choose a model and account that
support background streaming. Review provider storage requirements first.
The stream context also closes the SDK transport if setup fails.

```python
from llm_pit_stop import Guard
from llm_pit_stop.cancellation import openai_background

async def generate(client, model, prompt):
    stream = await client.responses.create(
        model=model, input=prompt, background=True, stream=True
    )
    async with stream:
        events = aiter(stream)
        first = await anext(events)
        if first.type != "response.created":
            raise RuntimeError("expected response.created before text")
        hook = openai_background(client, first.response)

        async def text():
            async for event in events:
                if event.type == "response.output_text.delta":
                    yield event.delta
                elif event.type in {"error", "response.failed", "response.incomplete"}:
                    raise RuntimeError("provider stream failed")

        async with Guard.text(stop_at="[END]").awrap(
            text(), cancel_remote=hook, cleanup_timeout=3
        ) as session:
            approved = "".join([chunk async for chunk in session])
        return approved, session.report
```

The response ID is taken from the creation event. The hook rejects foreground
responses or invalid IDs. If setup fails before the guard owns the stream,
the caller remains responsible for any running background job. Use the same
project and client as creation. The helper derives a client with retries
disabled for the cancellation call. Set an SDK timeout for synchronous calls.
Use the synchronous OpenAI client with Guard.wrap on a sync source. A sync
OpenAI hook on an async guard or vice versa fails without sending the request.
Async cleanup_timeout is cooperative and applies separately to the hook and
local close. It cannot interrupt blocking custom synchronous code.

[Responses cancellation](https://developers.openai.com/api/reference/resources/responses/methods/cancel)
and [background streaming](https://developers.openai.com/api/docs/guides/background).

## vLLM

```python
from llm_pit_stop import Guard
from llm_pit_stop.cancellation import vllm_abort

async def consume(engine, request_id, text_deltas):
    hook = vllm_abort(engine, request_id)
    async with Guard.text(stop_at="[END]").awrap(
        text_deltas, cancel_remote=hook
    ) as session:
        approved = [part async for part in session]
    return "".join(approved), session.report
```

Supply text deltas for the same active request, not cumulative snapshots.
This integration requires [direct engine access](https://docs.vllm.ai/en/stable/api/vllm/v1/engine/async_llm/).
An OpenAI-compatible HTTP endpoint alone does not expose that Python object.
Use an async engine with an awaitable abort method. A missing or already
finished request may be a no-op. Do not infer a confirmed stop from it.

## Other providers and validation

For Anthropic, Gemini, Groq, Ollama and custom endpoints use local cleanup
or provide an explicit documented cancellation hook for the relevant API.
No portable provider-level guarantee is assumed. For custom hooks, reserve
True for explicit terminal evidence for the same request.

OpenTelemetry records llm_pit_stop.remote_cancel.duration in seconds per
attempt with the outcome status. This is hook latency through response or
failure, not time to the final GPU operation. No request ID, URL, response
body, token content or exception message is attached.

Run the offline demonstration with python examples/provider_cancellation.py
after installing the package. Run python -m pytest tests/test_provider_cancellation.py
with the optional OpenAI SDK installed for transport-level contract tests.
The fixtures make no inference calls. Before claiming live provider support,
test a real authorized generation, stop it early, compare its ID and terminal
state with the provider, check that a second simultaneous request was unaffected,
and record usage separately. Never store prompts or credentials in the report.
