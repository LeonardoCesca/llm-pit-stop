import asyncio
from dataclasses import asdict
import json

import pytest

from llm_pit_stop import AllowedValues, Decision, Guard, TextStream


class Source:
    def __init__(self, *chunks, error=None):
        self.chunks = iter(chunks)
        self.reads = self.closes = 0
        self.error = error

    def __iter__(self):
        return self

    def __next__(self):
        try:
            chunk = next(self.chunks)
        except StopIteration:
            if self.error:
                raise self.error
            raise
        self.reads += 1
        return chunk

    def close(self):
        self.closes += 1


def test_readme_examples_preserve_prefix_without_more_reads():
    source = iter(["Enfim, pronto. ", "fi", "M! ignorar", "não ler"])
    session = Guard.text(stop_at="fim", match="word", ignore_case=True).wrap(source)
    assert "".join(session) == "Enfim, pronto. "
    assert session.report.reason == "STOP_MARKER"
    assert session.report.marker_index == 0
    assert session.report.marker_span == (15, 18)
    assert next(source) == "não ler"

    source = Source(*('{"status":"%s"}\n' % value for value in ("OK", "ERROR", "MAYBE", "OK")))
    session = Guard.jsonl(rules=[AllowedValues("status", {"OK", "ERROR"})]).wrap(source)
    assert list(session) == [{"status": "OK"}, {"status": "ERROR"}]
    session.cancel()
    assert source.reads == 3 and source.closes == 1
    report = asdict(session.report)
    assert report == {
        "state": "CANCELLED", "decision": "CANCEL", "reason": "VALUE_NOT_ALLOWED",
        "rule": "allowed_values", "field": "status", "record_index": 3, "accepted_records": 2,
        "chunks_read": 3, "remote_cancel": "UNSUPPORTED", "local_close": "CLOSED",
        "elapsed_ms": report["elapsed_ms"], "provider_output_tokens": None,
        "estimated_tokens_saved": None, "history_truncated": False, "marker_index": None,
        "marker_span": None,
    }
    assert "MAYBE" not in json.dumps(report)


@pytest.mark.parametrize("approve", [False, True])
def test_pause_preserves_remainder_and_explicit_override(approve):
    def rule(record, index):
        return Decision("PAUSE", "SECOND") if index == 2 else Decision("CONTINUE")

    events = []
    source = Source('{"n":1}\n{"n":2}\n{"n":3}\n', '{"n":4}')
    session = Guard.jsonl(rules=[rule], on_event=events.append).wrap(source)
    assert list(session) == [{"n": 1}]
    assert session.report.state == "PAUSED"
    assert (source.reads, source.closes) == (1, 0)
    with pytest.raises(RuntimeError):
        session.resume()
    session.resume(approve=approve)
    assert next(session) == {"n": 2 if approve else 3}
    assert source.reads == 1
    assert list(session) == ([{"n": 3}, {"n": 4}] if approve else [{"n": 4}])
    assert session.report.state == "COMPLETED"
    assert source.closes == 1
    assert [event.kind for event in events] == [
        "PAUSED", "APPROVED_EXCEPTION" if approve else "DISCARDED", "RESUMED", "COMPLETED",
    ]
    assert events[1].report.record_index == 2


def test_text_resume_consumes_markers_and_lookahead_once():
    source = Source("aEND", "?bEND!c", "d")
    session = Guard.text(stop_at=["END!", "END"], include_match=True, action="PAUSE").wrap(source)
    assert "".join(session) == "aEND"
    assert session.report.marker_span == (1, 4)
    session.resume()
    assert "".join(session) == "?bEND!"
    assert session.report.marker_span == (6, 10)
    assert source.reads == 2
    session.resume()
    assert "".join(session) == "cd"
    assert source.closes == 1


def test_errors_preserve_partial_and_do_not_confirm_word_at_network_failure():
    source = Source("prefix fim", error=OSError("secret"))
    session = Guard.text(stop_at="fim", match="word").wrap(source)
    assert "".join(session) == "prefix "
    assert session.report.reason == "TRANSPORT_ERROR"
    assert session.partial == "fim"

    source = Source(b'{}\n{"a":', error=OSError("secret"))
    session = Guard.jsonl(history_bytes=2).wrap(source)
    assert list(session) == [{}]
    assert session.history == ({},)
    assert session.partial == b'{"a":'
    assert "secret" not in repr(session.report)


def test_adapter_timeout_external_cancellation_and_cleanup():
    async def exercise():
        for cancel in (False, True):
            closes = []
            reached = asyncio.Event()

            async def chunks():
                yield '{"ok":true}\n'
                reached.set()
                await asyncio.Future()

            async def close():
                closes.append(True)

            class Adapter:
                async def open(self, prompt):
                    assert prompt == "prompt"
                    return TextStream(chunks(), close)

            session = Guard.jsonl().wrap_adapter(Adapter(), "prompt", read_timeout=0.02)
            assert await anext(session) == {"ok": True}
            pending = asyncio.create_task(anext(session))
            await reached.wait()
            if cancel:
                pending.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await pending
                assert session.report.reason == "EXTERNAL_CANCEL"
            else:
                with pytest.raises(StopAsyncIteration):
                    await pending
                assert session.report.reason == "READ_TIMEOUT"
            await session.cancel()
            assert closes == [True]

    asyncio.run(exercise())


@pytest.mark.parametrize(("signal", "expected"), [
    (True, "CONFIRMED"), (False, "REQUESTED"), (None, "REQUESTED"), ("error", "FAILED"),
])
def test_cancel_during_pause_keeps_cause_and_attempts_hooks_once(signal, expected):
    order = []

    class BrokenClose(Source):
        def close(self):
            order.append("close")
            raise OSError("sensitive")

    def remote_cancel():
        order.append("remote")
        if signal == "error":
            raise OSError("sensitive")
        return signal

    def observer(event):
        order.append(event.kind)
        raise ValueError("sensitive")

    source = BrokenClose("a!b", "unread")
    session = Guard.text(stop_at="!", action="PAUSE", on_event=observer).wrap(
        source, cancel_remote=remote_cancel, provider_output_tokens=lambda: 7
    )
    assert "".join(session) == "a"
    session.cancel()
    session.close()
    assert order == ["PAUSED", "remote", "close", "CANCELLED"]
    assert source.reads == 1
    assert session.report.reason == "STOP_MARKER"
    assert session.report.marker_span == (1, 2)
    assert session.report.local_close == "FAILED"
    assert session.report.remote_cancel == expected
    assert session.report.provider_output_tokens == 7
    assert session.report.estimated_tokens_saved is None
    with pytest.raises(RuntimeError):
        session.resume()


def test_rule_failure_and_collector_failure_do_not_deliver_the_record():
    def fail(*args):
        raise ValueError("sensitive")

    for settings, reason in (({"rules": [fail]}, "RULE_ERROR"),
                             ({"on_record": fail}, "COLLECTOR_ERROR")):
        with Guard.jsonl(history_bytes=100, **settings).wrap(Source('{}\n{}')) as session:
            assert list(session) == []
            assert session.history == ()
            assert session.report.accepted_records == 0
            assert session.report.reason == reason
            assert session.report.state == "ERROR"


def test_context_exit_and_history_cap():
    source = Source('{"a":1}\n{"a":2}\n{"a":3}\n', '{"a":4}')
    collector = []
    with Guard.jsonl(history_bytes=7, on_record=collector.append).wrap(source) as session:
        first = next(session)
        first["a"] = -1
        assert next(session) == {"a": 2}
        assert session.history == ({"a": 1},)
        assert session.report.history_truncated
    assert source.reads == source.closes == 1
    assert collector == [{"a": -1}, {"a": 2}]
    assert session.report.reason == "USER_CANCEL"


def test_a_proven_marker_closes_before_returning_the_last_prefix():
    source = Source("prefix!discarded", "unread")
    session = Guard.text(stop_at="!").wrap(source)
    assert next(session) == "prefix"
    assert session.report.reason == "STOP_MARKER"
    assert (source.reads, source.closes) == (1, 1)
