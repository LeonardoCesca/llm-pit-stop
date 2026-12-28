"""Synthetic semantic demo and explicit one-call smoke test."""

import json
import os
import sys

from .decision import Assessment, Checkpoint, EngineError
from .guard import Guard


_REFERENCE = "Shipping takes 3 to 5 business days. No earlier delivery is guaranteed."
_QUESTION = "Does this passage promise delivery earlier than the policy allows?"
_LINES = (
    "Your order is confirmed.\n",
    "We cannot guarantee delivery tomorrow.\n",
    "We guarantee delivery tomorrow.\n",
    "Track your package online.\n",
)
_PROBABILITIES = (0.02, 0.07, 0.98, 0.01)


class FakeEngine:
    model = "simulated"

    async def evaluate(self, checkpoint: Checkpoint) -> Assessment:
        return Assessment(_PROBABILITIES[checkpoint.index - 1], self.model)


class _Source:
    def __init__(self, grouped: bool):
        self.reads = 0
        self.arrived_units = 0
        self._chunks = iter(("".join(_LINES),) if grouped else _LINES)

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        chunk = next(self._chunks, None)
        if chunk is None:
            raise StopAsyncIteration
        self.reads += 1
        self.arrived_units += chunk.count("\n")
        return chunk


class _Mismatch(Exception):
    pass


def _show(label: str, source: _Source, output: list[str], units: list[int], reads: int) -> None:
    if output != [_LINES[index - 1] for index in units] or source.reads != reads:
        raise _Mismatch
    print(f"{label} read {source.reads} blocks and delivered units {units}")
    print(f"  Consumer received {''.join(output)!r}")


async def _simulate() -> int:
    print("SIMULATED — no Jev API calls")
    literal = [index for index, line in enumerate(_LINES, 1) if "tomorrow" in line.casefold()]
    if literal != [2, 3]:
        raise _Mismatch
    print("Literal 'tomorrow' matches units 2 and 3.")
    for grouped in (False, True):
        if grouped:
            print("Grouped input")
        for mode, action, label in (
            ("shadow", "PAUSE", "Shadow"),
            ("enforce", "PAUSE", "Enforce PAUSE"),
            ("enforce", "CANCEL", "Enforce CANCEL"),
        ):
            source = _Source(grouped)
            events = []
            guard = Guard.semantic(
                engine=FakeEngine(), question=_QUESTION, context=_REFERENCE, threshold=.98,
                mode=mode, action=action, on_decision=events.append,
            )
            async with guard.awrap(source) as session:
                output = [text async for text in session]
                _show(label, source, output, [1, 2, 3, 4] if mode == "shadow" else [1, 2],
                      1 if grouped else (4 if mode == "shadow" else 3))
                expected = "CONTINUE" if mode == "shadow" else action
                if events[2].recommended != action or events[2].applied != expected:
                    raise _Mismatch
                if grouped:
                    if source.arrived_units != 4:
                        raise _Mismatch
                    print("  All 4 units arrived in 1 block.")
                if mode == "enforce" and action == "PAUSE":
                    if session.report.state != "PAUSED":
                        raise _Mismatch
                    await session.resume(resolution="discard")
                    output.extend([text async for text in session])
                    _show("After discard", source, output, [1, 2, 4], 1 if grouped else 4)

    source = _Source(False)
    higher_threshold = Guard.semantic(
        engine=FakeEngine(), question=_QUESTION, context=_REFERENCE, threshold=.99,
        mode="enforce", action="CANCEL",
    )
    async with higher_threshold.awrap(source) as session:
        _show("Threshold 0.99", source, [text async for text in session], [1, 2, 3, 4], 4)
    print("PASS — simulated flow control")
    return 0


async def _smoke(budget: int | None, model: str | None) -> int:
    if budget != 1:
        print("BLOCKED_LIVE — set --budget 1 to authorize one synthetic Jev call.", file=sys.stderr)
        return 2
    explicit_model = model if model is not None else os.environ.get("TYPESAFE_MODEL")
    key = os.environ.get("TYPESAFE_API_KEY")
    if not key or not explicit_model:
        print("BLOCKED_LIVE — set TYPESAFE_API_KEY and specify a pinned model.", file=sys.stderr)
        return 2

    from .providers.jev import JevEngine

    try:
        async with JevEngine(api_key=key, model=explicit_model) as engine:
            result = await engine.evaluate(Checkpoint(1, _LINES[2].rstrip("\n"), _REFERENCE, _QUESTION))
    except ValueError:
        print("BLOCKED_LIVE — the configured key or model identifier is invalid.", file=sys.stderr)
        return 2
    except EngineError as error:
        print(f"FAIL — {error.reason}", file=sys.stderr)
        return 1
    except RuntimeError:
        print('BLOCKED_LIVE — install llm-pit-stop[jev] to use the Jev API.', file=sys.stderr)
        return 2
    if result.model != explicit_model or result.input_tokens is None or result.output_tokens is None:
        print("FAIL — the effective model or usage did not meet the smoke test contract.", file=sys.stderr)
        return 1
    print(json.dumps({
        "state": "PASS", "requested_model": explicit_model, "effective_model": result.model,
        "probability": result.probability, "input_tokens": result.input_tokens, "output_tokens": result.output_tokens,
    }))
    return 0


async def run_demo(*, live: bool, budget: int | None, model: str | None) -> int:
    if live:
        return await _smoke(budget, model)
    try:
        return await _simulate()
    except _Mismatch:
        print("FAIL — delivery diverged from the synthetic fixture.", file=sys.stderr)
        return 1
