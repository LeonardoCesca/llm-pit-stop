"""Review the visible response one line at a time from an interactive prompt."""

import argparse
import asyncio
import hashlib
import os
from collections.abc import Callable
from dataclasses import asdict
from importlib.util import find_spec
from pathlib import Path

from examples.groq_usage import GroqMeasurementAdapter, GroqUsage
from examples.token_reports import compare_reports, save_report, visible_tokens
from llm_pit_stop import (
    Adapter,
    Breakpoint,
    EventStreamAdapter,
    LiteLLMAdapter,
    SessionState,
    TextStream,
    TransportState,
)


DEFAULT_MAX_TOKENS = 1024
GROQ_GPT_OSS_MODELS = {"groq/openai/gpt-oss-20b", "groq/openai/gpt-oss-120b"}


class StepStream:
    """Hold the next local read until the user advances past a completed line."""

    def __init__(self, adapter: Adapter) -> None:
        self._adapter = adapter
        self.ready = asyncio.Event()
        self.advance = asyncio.Event()

    async def open(self, prompt: str) -> TextStream:
        stream = await self._adapter.open(prompt)

        async def chunks():
            async for fragment in stream.chunks:
                for part in fragment.splitlines(keepends=True):
                    yield part
                    if part.endswith("\n"):
                        self.ready.set()
                        await self.advance.wait()
                        self.advance.clear()

        return TextStream(chunks(), stream.close)


def local_adapter() -> Adapter:
    async def events(prompt: str):
        yield {"kind": "start"}
        yield {"text": f"Step 1: received the question \"{prompt}\".\n"}
        yield {"text": "Step 2: "}
        yield {"text": "prepared a demonstration response.\nAnswer: local test complete."}

    return EventStreamAdapter(events, text_from_event=lambda event: event.get("text"))


def live_adapter(
    max_tokens: int,
    reasoning_effort: str | None,
    on_finish_reason: Callable[[str], None],
    usage: GroqUsage,
    require_groq_usage: bool,
) -> tuple[Adapter, str, str | None]:
    if find_spec("dotenv") is None:
        raise RuntimeError('Install ".[groq]" for Groq or ".[test,litellm]" for other providers.')

    from dotenv import load_dotenv

    load_dotenv(Path(__file__).with_name(".env"), override=False)
    model = os.environ.get("LLM_PIT_STOP_LIVE_MODEL")
    if not model:
        raise RuntimeError("Set LLM_PIT_STOP_LIVE_MODEL in the environment or .env.")

    key_env = os.environ.get("LLM_PIT_STOP_LIVE_KEY_ENV")
    if key_env and not os.environ.get(key_env):
        raise RuntimeError(f"Set {key_env} in the environment or .env.")
    if reasoning_effort is None and model in GROQ_GPT_OSS_MODELS:
        reasoning_effort = "low"
    if model.startswith("groq/") and find_spec("groq") is not None:
        key_env = key_env or "GROQ_API_KEY"
        api_key = os.environ.get(key_env)
        if not api_key:
            raise RuntimeError(f"Set {key_env} in the environment or .env.")
        return (
            GroqMeasurementAdapter(
                model,
                api_key=api_key,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                usage=usage,
                on_finish_reason=on_finish_reason,
            ),
            model,
            reasoning_effort,
        )
    if require_groq_usage:
        raise RuntimeError('To save usage data, choose a groq/ model and install ".[groq]".')
    if find_spec("litellm") is None:
        raise RuntimeError('For other providers, run python -m pip install ".[test,litellm]".')
    return (
        LiteLLMAdapter(
            model,
            max_completion_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            on_finish_reason=on_finish_reason,
        ),
        model,
        reasoning_effort,
    )


async def review_response(adapter: Adapter, prompt: str, finish_reasons: list[str]) -> tuple[str, str]:
    steps = StepStream(adapter)
    session = Breakpoint(steps, cancel_timeout=5)
    shown = ""
    try:
        await session.start(prompt)
        while True:
            async with asyncio.timeout(30):
                while not steps.ready.is_set() and session.status().worker_pending:
                    await asyncio.sleep(0.02)

            snapshot = session.get_response()
            delta = snapshot[len(shown):]
            if delta:
                print(delta, end="" if delta.endswith("\n") else "\n", flush=True)
            shown = snapshot

            if not steps.ready.is_set():
                status = session.status()
                if status.state is SessionState.FAILED:
                    raise RuntimeError(f"Stream capture failed with {status.failure}.")
                if not shown.strip():
                    if "length" in finish_reasons:
                        raise RuntimeError(
                            "The model reached its token limit before returning visible text. "
                            "Increase --max-tokens and try again."
                        )
                    raise RuntimeError(
                        "The provider ended the stream before returning visible text. "
                        "Try a shorter question or a model that streams text."
                    )
                break

            steps.ready.clear()
            if delta.strip():
                try:
                    choice = await asyncio.to_thread(input, "Press Enter to continue or q to stop. ")
                except EOFError:
                    choice = "q"
                if choice.strip().lower() == "q":
                    await session.pause()
                    print(f"On final pause {session.status().state} / {session.status().transport}")
                    break
            steps.advance.set()
    finally:
        await session.cancel()
        print(f"After cleanup {session.status().state} / {session.status().transport}")

    if session.get_response() != shown:
        raise RuntimeError("The captured text changed after cleanup.")
    if session.status().transport is not TransportState.CLOSED:
        raise RuntimeError("The local transport close could not be confirmed.")
    if "length" in finish_reasons:
        print("The model reached its token limit. The response may be incomplete.")
    print("PASS — text preserved and local transport closed.")
    result = "interrupted" if session.status().state is SessionState.CANCELLED else "complete"
    return shown, result


def main() -> None:
    parser = argparse.ArgumentParser(description="Enter a question and step through the response.")
    parser.add_argument("--live", action="store_true", help="Allow one call to the configured model.")
    parser.add_argument("--prompt", help="Supply the question without typing it interactively.")
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="Output token limit for live mode. Default %(default)s.",
    )
    parser.add_argument("--reasoning-effort", help="Reasoning effort if the chosen model supports it.")
    parser.add_argument("--report", type=Path, help="Save metrics from a Groq call to a new JSON file.")
    parser.add_argument(
        "--compare",
        nargs=2,
        type=Path,
        metavar=("COMPLETE", "INTERRUPTED"),
        help="Compare two local reports offline.",
    )
    parser.add_argument(
        "--reported-completion-tokens",
        type=int,
        help="With --compare, supply the interrupted call's output token count from the Groq log.",
    )
    args = parser.parse_args()
    if args.reported_completion_tokens is not None and (
        args.compare is None or args.reported_completion_tokens < 0
    ):
        parser.error("--reported-completion-tokens requires --compare and a nonnegative value.")
    if args.compare:
        if args.live or args.report or args.prompt is not None:
            parser.error("--compare only accepts existing reports.")
        try:
            compare_reports(*args.compare, args.reported_completion_tokens)
        except (OSError, ValueError) as error:
            parser.exit(1, f"FAIL — {error}\n")
        return
    if args.report:
        if not args.live:
            parser.error("--report requires --live.")
        if args.report.exists() or args.report.is_symlink() or not args.report.parent.is_dir():
            parser.error("--report must point to a new file in an existing directory.")
    if args.max_tokens <= 0:
        parser.error("--max-tokens must be positive.")

    try:
        prompt = args.prompt if args.prompt is not None else input("Enter your question. ")
    except EOFError:
        parser.error("Enter a question or pass --prompt.")
    if not prompt.strip():
        parser.error("The question must contain text.")

    finish_reasons: list[str] = []
    usage = GroqUsage()
    try:
        if args.live:
            adapter, model, effort = live_adapter(
                args.max_tokens, args.reasoning_effort, finish_reasons.append, usage, bool(args.report)
            )
            print(f"Live mode uses {model} for one call with an output limit of {args.max_tokens} tokens.")
            prompt = (
                "Answer in the language of the question with a brief public explanation. "
                "If the question needs current data you lack, say so. "
                "Write one or two explanation lines starting with 'Step 1:' or 'Step 2:'. "
                f"End with a separate line starting with 'Answer:'.\n\nQuestion: {prompt}"
            )
        else:
            adapter = local_adapter()
            print("Local mode uses simulated events.")
        text, result = asyncio.run(review_response(adapter, prompt, finish_reasons))
        if args.live:
            tokens = visible_tokens(model, text)
            byte_count = len(text.encode("utf-8"))
            if tokens is None:
                print(f"Preserved text uses {byte_count} bytes. The tokenizer is unavailable.")
            else:
                print(f"Preserved text uses {tokens} visible tokens and {byte_count} bytes.")
            if usage.completion_tokens is None:
                print("Output usage is unavailable. Token savings are unknown.")
            else:
                print(
                    f"Groq reported input={usage.prompt_tokens}, "
                    f"output={usage.completion_tokens}, total={usage.total_tokens}."
                )
            if usage.request_id:
                print(f"Groq request ID {usage.request_id}")
            if args.report:
                save_report(
                    args.report,
                    {
                        "config": {
                            "model": model,
                            "max_tokens": args.max_tokens,
                            "reasoning_effort": effort,
                            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                        },
                        "result": result,
                        "finish_reason": finish_reasons[-1] if finish_reasons else None,
                        "visible_tokens": tokens,
                        "visible_bytes": byte_count,
                        **asdict(usage),
                    },
                )
                print(f"Report saved to {args.report}.")
    except TimeoutError:
        parser.exit(1, "FAIL — the next step took more than 30 seconds.\n")
    except RuntimeError as error:
        parser.exit(1, f"FAIL — {error}\n")
    except OSError as error:
        parser.exit(1, f"FAIL — {error}\n")


if __name__ == "__main__":
    main()
