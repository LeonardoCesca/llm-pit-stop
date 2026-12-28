import asyncio
import json
from math import nextafter
from random import Random

import pytest

from llm_pit_stop import AllowedValues, EventStreamAdapter, Guard, RecordLimit
from llm_pit_stop.decision import Assessment, AssessmentFailure, EngineError


class FakeEngine:
    model = "synthetic-requested"

    def __init__(self, result=.1):
        self.result = result
        self.received = []

    async def evaluate(self, checkpoint):
        self.received.append(checkpoint)
        if isinstance(self.result, Exception):
            raise self.result
        probability = self.result(checkpoint) if callable(self.result) else self.result
        return Assessment(probability, "synthetic-effective", 3, 1)


class Source:
    def __init__(self, *chunks, error=None, close_error=None):
        self.chunks = iter(chunks)
        self.reads = self.closes = 0
        self.error = error
        self.close_error = close_error

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            chunk = next(self.chunks)
        except StopIteration:
            if self.error:
                raise self.error
            raise StopAsyncIteration from None
        self.reads += 1
        return chunk

    async def aclose(self):
        self.closes += 1
        if self.close_error:
            raise self.close_error


async def collect(session):
    return [fragment async for fragment in session]


def test_shadow_and_enforce_differ_only_in_applied_policy():
    async def run():
        for mode in ("shadow", "enforce"):
            source = Source("safe\r\n", "suspect\n", "tail")
            engine = FakeEngine(lambda checkpoint: .98 if checkpoint.text == "suspect" else .02)
            events = []
            guard = Guard.semantic(
                engine=engine, question="Is this a violation?", context="Reference",
                mode=mode, action="PAUSE", threshold=.98, on_decision=events.append,
            )
            async with guard.awrap(source, provider_output_tokens=lambda: 10) as session:
                result = await collect(session)
                if mode == "shadow":
                    assert result == ["safe\r\n", "suspect\n", "tail"]
                    assert source.reads == 3
                else:
                    assert result == ["safe\r\n"]
                    assert source.reads == 2
                    assert session.report.state == "PAUSED"
                    assert await collect(session) == []
                    await session.resume(resolution="discard")
                    assert await collect(session) == ["tail"]
            assert source.closes == 1
            assert [c.text for c in engine.received] == ["safe", "suspect", "tail"]
            assert [c.context for c in engine.received] == ["Reference"] * 3
            assert session.report.suggested_violations == 1
            assert session.report.units_assessed == session.report.units_eligible == 3
            assert session.report.units_delivered == (3 if mode == "shadow" else 2)
            assert session.report.effective_model == "synthetic-effective"
            assert session.report.requested_model == "synthetic-requested"
            assert session.report.evaluator_input_tokens == 9
            assert session.report.evaluator_output_tokens == 3
            assert session.report.provider_output_tokens == 10
            assert session.report.coverage_complete and session.report.usage_complete
            assert events[1].recommended == "PAUSE"
            assert events[1].applied == ("CONTINUE" if mode == "shadow" else "PAUSE")
            assert events[1].probability == .98
            assert json.loads(json.dumps(session.report.to_dict()))["mode"] == mode

    asyncio.run(run())


@pytest.mark.parametrize("resolution", ["approve", "discard"])
def test_grouped_pause_resumes_without_rereads_or_duplicate_assessments(resolution):
    async def run():
        engine = FakeEngine(lambda checkpoint: float(checkpoint.index == 2))
        source = Source("a\nb\n\r\nc\n", "d")
        guard = Guard.semantic(engine=engine, question="Question?", mode="enforce")
        async with guard.awrap(source) as session:
            assert await collect(session) == ["a\n"]
            assert source.reads == 1
            await session.resume(resolution=resolution)
            if resolution == "approve":
                assert await anext(session) == "b\n"
            assert await anext(session) == "\r\n"
            assert await anext(session) == "c\n"
            assert source.reads == 1
            assert await collect(session) == ["d"]
            assert session.report.first_reason == "SEMANTIC_VIOLATION"
        assert [item.index for item in engine.received] == [1, 2, 3, 4]
        assert source.closes == 1

    asyncio.run(run())


def test_jsonl_checks_rules_first_and_preserves_original_lines():
    async def run():
        engine = FakeEngine()
        rules = [AllowedValues("status", {"OK"}, "PAUSE"), RecordLimit(3)]
        source = Source('  {"status": "OK", "note": "é"}\r\n \n{"status":"NO"}\n', '{"status":"OK"}')
        guard = Guard.semantic(engine=engine, checkpoint="jsonl", question="Question?", rules=rules)
        async with guard.wrap(source) as session:
            assert await collect(session) == ['  {"status": "OK", "note": "é"}\r\n', " \n"]
            assert session.report.reason == "VALUE_NOT_ALLOWED"
            assert source.reads == 1
            await session.resume(approve=True)
            assert await collect(session) == ['{"status":"NO"}\n', '{"status":"OK"}']
            assert session.report.units_without_assessment == 1
            assert not session.report.coverage_complete
            assert [item.index for item in engine.received] == [1, 3]

    asyncio.run(run())


@pytest.mark.parametrize("outcome", ["INVALID_JSON", "DUPLICATE_KEY", "NOT_OBJECT", "NONFINITE_NUMBER"])
def test_invalid_json_never_reaches_engine(outcome):
    async def run():
        invalid = {
            "INVALID_JSON": "{",
            "DUPLICATE_KEY": '{"x":1,"x":2}',
            "NOT_OBJECT": "[]",
            "NONFINITE_NUMBER": '{"x":1e999}',
        }[outcome]
        source = Source("{}\r\n" + invalid + "\n", "unread")
        engine = FakeEngine()
        async with Guard.semantic(engine=engine, checkpoint="jsonl", question="Question?").awrap(source) as session:
            assert await collect(session) == ["{}\r\n"]
            assert session.report.first_reason == outcome
        assert source.reads == source.closes == 1
        assert len(engine.received) == 1

    asyncio.run(run())


def test_limits_and_transport_failure_do_not_deliver_incomplete_unit():
    async def run():
        for chunks, settings, error, expected, reason, assessments in (
            (("éé\r", "\n"), {"max_unit_bytes": 4}, None, ["éé\r\n"], None, 1),
            (("ééa", "\n"), {"max_unit_bytes": 4}, None, [], "BUFFER_LIMIT", 0),
            (("a\nb\n",), {"max_buffer_bytes": 3}, None, [], "BUFFER_LIMIT", 0),
            (("a\n", "incomplete"), {}, OSError("PRIVATE_ERROR"), ["a\n"], "TRANSPORT_ERROR", 1),
            (("",), {}, None, [], None, 0),
        ):
            source = Source(*chunks, error=error)
            engine = FakeEngine()
            async with Guard.semantic(engine=engine, question="Question?", **settings).awrap(source) as session:
                assert await collect(session) == expected
                assert session.report.reason == reason
            assert len(engine.received) == assessments
            assert source.closes == 1
            assert "PRIVATE_ERROR" not in repr(session.report)

    asyncio.run(run())


@pytest.mark.parametrize("checkpoint", ["line", "jsonl"])
def test_transport_fragmentation_keeps_output_and_decisions(checkpoint):
    async def run():
        data = "café\r\n\r\nfinal" if checkpoint == "line" else '{"é": 1}\r\n\r\n{"🌍": 2}'
        cases = [[data], list(data), *([data[:i], data[i:]] for i in range(len(data) + 1))]
        for seed in range(100):
            rng = Random(seed)
            cuts = [0, *sorted(rng.sample(range(1, len(data)), rng.randrange(len(data)))), len(data)]
            cases.append([data[a:b] for a, b in zip(cuts, cuts[1:])])
        for chunks in cases:
            engine = FakeEngine(lambda item: 0 if item.index == 1 else nextafter(.95, 1))
            events = []
            guard = Guard.semantic(
                engine=engine, checkpoint=checkpoint, question="Question?", on_decision=events.append,
            )
            async with guard.awrap(Source(*chunks)) as session:
                assert "".join(await collect(session)) == data
            assert [(event.index, event.recommended, event.applied) for event in events] == [
                (1, "CONTINUE", "CONTINUE"), (2, "PAUSE", "CONTINUE"),
            ]

    asyncio.run(run())


def test_validation_precedes_any_read_and_adapter_opens_once():
    for settings in (
        {"question": "   "}, {"context": "abc", "max_context_bytes": 2}, {"max_question_bytes": 1},
        {"checkpoint": "chunk"}, {"max_checks": True}, {"timeout_ms": 0}, {"model": "wrong"},
        {"max_buffer_bytes": -1}, {"redact": False},
    ):
        with pytest.raises((ValueError, TypeError)):
            Guard.semantic(engine=FakeEngine(), **({"question": "Question?"} | settings))

    guard = Guard.semantic(engine=FakeEngine(.98), question="Question?", mode="enforce")

    class SyncSource:
        def __iter__(self):
            pytest.fail("semantic mode tried to open a sync source")

    with pytest.raises(TypeError, match="async"):
        guard.wrap(SyncSource())

    async def run():
        openings = []
        events = Source({"delta": "a\nb"})

        def open_source(prompt):
            openings.append(prompt)
            return events

        adapter = EventStreamAdapter(open_source, text_from_event=lambda event: event["delta"])
        async with guard.wrap_adapter(adapter, "one call") as session:
            assert await collect(session) == []
            assert session.report.state == "PAUSED"
            await session.resume(resolution="approve")
            assert await collect(session) == ["a\n"]
            assert session.report.state == "PAUSED"
        assert session.report.reason == "SEMANTIC_VIOLATION"
        assert session.report.state == "CANCELLED"
        assert events.closes == 1
        assert openings == ["one call"]

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["shadow", "enforce"])
def test_budget_auth_and_no_assessment_are_visible(mode):
    async def run():
        for response, expected in ((.0, "BUDGET_EXHAUSTED"), (EngineError(AssessmentFailure.AUTH_ERROR), "AUTH_ERROR")):
            engine = FakeEngine(response)
            events = []
            source = Source("one\ntwo\nthree")
            guard = Guard.semantic(
                engine=engine, question="Question?", mode=mode, max_checks=1, on_decision=events.append,
            )
            delivered = []
            async with guard.awrap(source) as session:
                while True:
                    delivered.extend(await collect(session))
                    if session.report.state != "PAUSED":
                        break
                    assert session.report.reason == expected
                    await session.resume(resolution="approve")
            assert delivered == ["one\n", "two\n", "three"]
            assert session.report.calls_attempted == len(engine.received) == 1
            assert session.report.units_without_assessment == (2 if expected == "BUDGET_EXHAUSTED" else 3)
            assert session.report.suggested_violations == 0
            assert session.report.usage_complete == (expected == "BUDGET_EXHAUSTED")
            assert not session.report.coverage_complete
            assert events[-1].status == "NO_ASSESSMENT"
            assert events[-1].probability is None
            if response == 0:
                assert events[0].probability == 0

    asyncio.run(run())
