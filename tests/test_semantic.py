import asyncio
import json
from math import nextafter
from random import Random
import sys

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


def test_redaction_original_output_and_safe_observers(caplog, capsys):
    async def run():
        engine = FakeEngine()
        contexts = []
        observer_error = RuntimeError("OBSERVER_EXCEPTION_SENTINEL")

        def redact(context, passage):
            contexts.append((context, passage))
            return "redacted reference", "redacted passage"

        def observer(event):
            raise observer_error

        source = Source("PASSAGE_SENTINEL\r\n")
        guard = Guard.semantic(
            engine=engine, question="QUESTION_SENTINEL", context="REFERENCE_SENTINEL", redact=redact,
            on_decision=observer, on_event=observer, mode="enforce",
        )
        async with guard.awrap(source) as session:
            assert await collect(session) == ["PASSAGE_SENTINEL\r\n"]
        assert contexts == [("REFERENCE_SENTINEL", "PASSAGE_SENTINEL")]
        sent, = engine.received
        assert (sent.context, sent.text, sent.question) == (
            "redacted reference", "redacted passage", "QUESTION_SENTINEL",
        )
        assert session.report.observer_failures == 2
        assert session.report.state == "COMPLETED"
        evidence = repr(session) + repr(guard) + repr(sent) + json.dumps(session.report.to_dict())
        evidence += caplog.text + capsys.readouterr().out
        assert all(item not in evidence for item in [
            "SENTINEL", "redacted reference", "redacted passage",
        ])

    asyncio.run(run())


@pytest.mark.parametrize("result", ["exception", "unit_limit", "context_limit"])
def test_bad_redaction_never_sends(result):
    def redact(context, passage):
        if result == "exception":
            raise OSError("PRIVATE_REDACTION_EXCEPTION")
        if result == "unit_limit":
            return context, "😀"
        return "😀", passage

    async def run():
        engine = FakeEngine()
        guard = Guard.semantic(
            engine=engine, question="Question?", max_unit_bytes=3, max_context_bytes=3,
            redact=redact, mode="enforce", action="CANCEL",
        )
        source = Source("key", "")
        async with guard.awrap(source) as session:
            assert await collect(session) == []
            assert session.report.reason == "REDACTION_ERROR"
            assert session.report.state == "PAUSED"
            await session.resume(resolution="approve")
            assert await collect(session) == ["key"]
        assert session.report.calls_attempted == 0
        assert session.report.failures == {"REDACTION_ERROR": 1}
        assert not engine.received
        assert "PRIVATE_REDACTION_EXCEPTION" not in repr(session.report)

    asyncio.run(run())


def test_timeout_engine_failure_and_partial_usage_are_distinct():
    async def run():
        class Engine:
            model = "fake-model"

            async def evaluate(self, checkpoint):
                if checkpoint.index == 1:
                    return Assessment(0, self.model, input_tokens=3)
                if checkpoint.index == 2:
                    try:
                        await asyncio.Future()
                    except asyncio.CancelledError:
                        raise EngineError(AssessmentFailure.PROVIDER_ERROR) from None
                raise OSError("ENGINE_EXCEPTION_SENTINEL")

        async with Guard.semantic(
            engine=Engine(), question="Question?", timeout_ms=15,
        ).awrap(Source("one\ntwo\nthree")) as session:
            assert await collect(session) == ["one\n", "two\n", "three"]
        report = session.report
        assert report.failures == {"TIMEOUT": 1, "ENGINE_ERROR": 1}
        assert report.calls_attempted == 3
        assert report.units_assessed == 1
        assert report.evaluator_input_tokens == 3
        assert report.evaluator_output_tokens is None
        assert not report.coverage_complete and not report.usage_complete
        assert "ENGINE_EXCEPTION_SENTINEL" not in repr(report)

    asyncio.run(run())


@pytest.mark.parametrize("late_error", [False, True])
def test_external_cancellation_ignores_late_engine_results_and_waits_for_cleanup(late_error):
    async def run():
        reached_engine, reached_close, release_close = (asyncio.Event() for _ in range(3))

        class LateEngine:
            model = "late-model"

            async def evaluate(self, checkpoint):
                reached_engine.set()
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    if late_error:
                        raise OSError("IGNORED_EXCEPTION") from None
                    return Assessment(0, self.model)

        class SlowClose(Source):
            async def aclose(self):
                reached_close.set()
                await release_close.wait()
                await super().aclose()

        source = SlowClose("sent\n", "unread", close_error=OSError("CLOSE_EXCEPTION_SENTINEL"))
        guard = Guard.semantic(engine=LateEngine(), question="Question?")
        async with guard.awrap(source) as session:
            pending = asyncio.create_task(anext(session))
            await reached_engine.wait()
            pending.cancel()
            async with asyncio.timeout(2):
                await reached_close.wait()
            pending.cancel()
            await asyncio.sleep(0)
            assert not pending.done()
            release_close.set()
            with pytest.raises(asyncio.CancelledError):
                await pending
        assert source.reads == source.closes == 1
        assert session.report.first_reason == session.report.reason == "EXTERNAL_CANCEL"
        assert session.report.state == "CANCELLED"
        assert session.report.local_close == "FAILED"
        assert session.report.calls_attempted == 1 and session.report.units_delivered == 0
        assert session.report.last_evaluation.probability is None
        assert "SENTINEL" not in repr(session.report)

    asyncio.run(run())


def test_concurrent_sessions_share_an_engine_without_mixing_state_or_tasks():
    async def run():
        class ConcurrentEngine:
            model = "shared-model"

            def __init__(self):
                self.active = set()
                self.calls = []

            async def evaluate(self, checkpoint):
                assert checkpoint.context not in self.active
                self.active.add(checkpoint.context)
                try:
                    await asyncio.sleep(0)
                    self.calls.append((checkpoint.context, checkpoint.index))
                    return Assessment(.99 if checkpoint.index == 2 else .01, self.model, 4, 0)
                finally:
                    self.active.remove(checkpoint.context)

        engine = ConcurrentEngine()

        async def one(index):
            source = Source(f"{index}a\n", f"{index}b\n", f"{index}c\n")
            guard = Guard.semantic(
                engine=engine, question="Question?", context=str(index), mode="enforce", action="CANCEL",
            )
            async with guard.awrap(source) as session:
                assert await collect(session) == [f"{index}a\n"]
            assert source.reads == 2 and source.closes == 1
            assert session.report.calls_attempted == 2
            assert session.report.evaluator_input_tokens == 8
            assert session.report.first_reason == "SEMANTIC_VIOLATION"

        before = set(asyncio.all_tasks())
        await asyncio.gather(*(one(index) for index in range(100)))
        assert set(asyncio.all_tasks()) == before
        assert sorted(engine.calls) == sorted((str(i), j) for i in range(100) for j in (1, 2))
        assert not engine.active

    asyncio.run(run())


def test_custom_engine_without_extra_and_legacy_line_rules(monkeypatch):
    from llm_pit_stop.providers.jev import JevEngine

    class LocalEngine:
        async def evaluate(self, checkpoint):
            return Assessment(.1, "custom")

    async def run():
        monkeypatch.setitem(sys.modules, "httpx", None)
        with pytest.raises(RuntimeError, match=r"Install llm-pit-stop\[jev\]"):
            async with JevEngine(api_key="sentinel-key", model="jev-custom"):
                pytest.fail("Jev opened without the extra")
        guard = Guard.semantic(
            engine=LocalEngine(), model="custom", rules=[AllowedValues("text", {"safe"})],
            question="Question?",
        )
        async with guard.awrap(Source("unsafe!\nsafe\n", "unread")) as session:
            assert await collect(session) == []
            assert session.report.reason == "VALUE_NOT_ALLOWED"
            assert session.report.calls_attempted == 0
        async with guard.awrap(Source("safe\n")) as session:
            assert await collect(session) == ["safe\n"]
            assert session.report.effective_model == "custom"

    asyncio.run(run())
