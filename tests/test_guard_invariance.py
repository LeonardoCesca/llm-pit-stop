import asyncio
import json
from random import Random
import re
from types import SimpleNamespace

from llm_pit_stop import (
    AllowedValues, AsyncIterableAdapter, EventStreamAdapter, Guard, LiteLLMAdapter, Record,
)
from llm_pit_stop.guard_demo import main


def _fragment(data, seed):
    rng = Random(seed)
    cuts = sorted(rng.sample(range(1, len(data)), rng.randrange(len(data))))
    return [data[left:right] for left, right in zip([0, *cuts], [*cuts, len(data)])]


def test_json_line_decisions_are_invariant_under_fragmentation():
    data = '{"status":"OK","é":"🌎"}\r\n\n{"status":"ERROR"}\n{"status":"MAYBE"}\n{}'
    data = data.encode()
    guard = Guard.jsonl(rules=[AllowedValues("status", {"OK", "ERROR"})])
    for chunks in (
        [[data], [bytes([b]) for b in data]]
        + [[data[:cut], data[cut:]] for cut in range(len(data) + 1)]
        + [_fragment(data, seed) for seed in range(100)]
    ):
        session = guard.wrap(chunks)
        assert list(session) == [{"status": "OK", "é": "🌎"}, {"status": "ERROR"}]
        assert session.report.record_index == 3
        assert session.report.reason == "VALUE_NOT_ALLOWED"


def test_text_decisions_are_invariant_under_random_fragmentation():
    data = "Enfim, fim2 e fim_extra. Café e Straße! [END] tail."
    guard = Guard.text(stop_at=["strasse!", "strasse", "[end]"], match="word", ignore_case=True)
    for seed in range(100):
        session = guard.wrap(_fragment(data, seed))
        assert "".join(session) == "Enfim, fim2 e fim_extra. Café e "
        assert session.report.marker_index == 0
        assert data[slice(*session.report.marker_span)] == "Straße!"


def test_one_hundred_async_sessions_remain_independent():
    async def exercise():
        async def run(index):
            closes = []
            reads = []

            async def chunks():
                try:
                    for status in (str(index), str(index + 1), str(index)):
                        reads.append(status)
                        await asyncio.sleep(0)
                        yield '{"status":"%s"}\n' % status
                finally:
                    closes.append(index)

            async with Guard.jsonl(rules=[AllowedValues("status", {str(index)})]).wrap(
                chunks()
            ) as session:
                assert [item async for item in session] == [{"status": str(index)}]
                assert session.report.reason == "VALUE_NOT_ALLOWED"
                assert session.report.record_index == 2
            assert reads == [str(index), str(index + 1)]
            assert closes == [index]

        await asyncio.gather(*(run(index) for index in range(100)))

    asyncio.run(exercise())


def test_local_iterable_and_three_adapters_make_the_same_decision(monkeypatch):
    chunks = ['{"status":"OK"}\n', '{"status":"MAYBE"}\n', '{"status":"OK"}\n']
    guard = Guard.jsonl(rules=[AllowedValues("status", {"OK"})])
    local = guard.wrap(iter(chunks))
    expected = list(local)

    async def exercise():
        calls = []
        for kind in ("iterable", "events", "litellm"):
            reads = []
            closes = []

            async def provider():
                try:
                    for fragment in chunks:
                        reads.append(fragment)
                        if kind == "events":
                            yield {"payload": {"delta": fragment}}
                        elif kind == "litellm":
                            delta = SimpleNamespace(content=fragment)
                            yield SimpleNamespace(choices=[SimpleNamespace(index=0, delta=delta)])
                        else:
                            yield fragment
                finally:
                    closes.append(kind)

            async def completion(**options):
                calls.append(options["model"])
                return provider()

            if kind == "iterable":
                adapter = AsyncIterableAdapter(lambda prompt: provider())
            elif kind == "events":
                adapter = EventStreamAdapter(
                    lambda prompt: provider(), text_from_event=lambda event: event["payload"]["delta"]
                )
            else:
                import sys
                monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(acompletion=completion))
                adapter = LiteLLMAdapter("provider/model")
            session = guard.wrap_adapter(adapter, "prompt")
            assert [record async for record in session] == expected
            assert session.report.rule == local.report.rule
            assert session.report.record_index == local.report.record_index
            assert session.report.reason == local.report.reason
            assert session.report.chunks_read == local.report.chunks_read
            assert session.report.remote_cancel == "UNSUPPORTED"
            assert reads == chunks[:2]
            assert closes == [kind]
        assert calls == ["provider/model"]

    asyncio.run(exercise())


def test_custom_decoder_and_offline_demo(capsys):
    class CsvRows:
        partial = ""

        def feed(self, chunk):
            for row in chunk.splitlines():
                name, status = row.split(",")
                yield Record({"name": name, "status": status})

        def finish(self):
            return iter(())

    guard = Guard(CsvRows, rules=[AllowedValues("status", {"OK"})], history_bytes=100)
    session = guard.wrap(["A,OK\nB,MAYBE"])
    assert list(session) == [{"name": "A", "status": "OK"}]
    assert session.history == ({"name": "A", "status": "OK"},)
    main()
    unprotected, protected, grouped, report = capsys.readouterr().out.splitlines()
    assert [re.findall(r"\d+", line) for line in (unprotected, protected, grouped)] == [
        ["50", "50", "0"], ["3", "2", "47"], ["1", "50", "2", "0"],
    ]
    assert json.loads(report)["reason"] == "VALUE_NOT_ALLOWED"
