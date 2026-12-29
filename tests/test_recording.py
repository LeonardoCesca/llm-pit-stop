import asyncio
import io
import json
import pytest
from llm_pit_stop import AsyncIterableAdapter, Breakpoint, Guard, Recording, Assessment
from llm_pit_stop.__main__ import cli
from llm_pit_stop import recording


def test_round_trip(tmp_path):
    calls = []

    def stream():
        calls.append(1)
        yield "á🙂 ["
        yield ""
        yield "END] secret"

    rec = Recording.capture(stream())
    path = tmp_path / "r.json"
    rec.save(path)
    with pytest.raises(FileExistsError):
        rec.save(path)
    loaded = Recording.load(path)
    assert loaded == rec and "secret" not in repr(rec)
    assert list(rec.replay()) == ["á🙂 [", "END] secret"]
    assert "".join(Guard.text(stop_at="[END]").wrap(loaded.replay())) == "á🙂 "
    assert "".join(Guard.text(stop_at="🙂").wrap(loaded.replay())) == "á"
    assert calls == [1]


def test_capture_and_semantic():
    class Engine:
        model = "local"

        async def evaluate(self, c):
            return Assessment(0.99 if c.index == 2 else 0.01, self.model)

    async def source():
        yield "first\nse"
        yield "cond\n"

    async def run():
        rec = await Recording.acapture(source())
        assert [x async for x in rec.areplay()] == ["first\nse", "cond\n"]
        guard = Guard.semantic(engine=Engine(), question="Block?", mode="enforce")
        async with guard.awrap(rec.areplay()) as session:
            assert [x async for x in session] == ["first\n"]
            assert session.report.state == "PAUSED"

    asyncio.run(run())


def test_cancel_wait():
    async def run():
        rec = Recording(((60_000_000_000, "X"),), 60_000_000_000)
        task = asyncio.create_task(anext(rec.areplay(speed=1)))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())


def test_schedule(monkeypatch):
    rec = Recording(((100000000, "A"), (100000000, "B"), (400000000, "C")), 500000000)
    now = [0.0]
    waits = []

    def sleep(s):
        waits.append(s)
        now[0] += s

    monkeypatch.setattr(recording.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(recording.time, "sleep", sleep)
    assert list(rec.replay()) == list("ABC") and not waits
    it = rec.replay(speed=2)
    assert next(it) == "A"
    now[0] += 0.01
    assert list(it) == ["B", "C"]
    assert waits == pytest.approx([0.05, 0.14])


@pytest.mark.parametrize("speed", [True, 0, -1, float("nan"), float("inf"), "x"])
def test_bad_speed(speed):
    with pytest.raises(ValueError):
        Recording.capture([]).replay(speed=speed)


@pytest.mark.parametrize("mode", ["completed", "paused", "failed", "limit"])
def test_session(mode, monkeypatch, tmp_path):
    if mode == "limit":
        monkeypatch.setattr(recording, "_MAX_EVENTS", 1)

    async def run():
        ready = asyncio.Event()

        async def source(prompt):
            yield "prefix"
            if mode == "failed":
                raise ValueError("secret")
            if mode == "paused":
                ready.set()
                await asyncio.Future()
            yield "end"

        adapter = AsyncIterableAdapter(source)
        with pytest.raises(TypeError):
            Breakpoint(adapter, record=1)
        session = Breakpoint(adapter, record=True)
        with pytest.raises(RuntimeError):
            await session.wait()
        with pytest.raises(RuntimeError):
            session.recording()
        await session.start("secret")
        if mode == "paused":
            await asyncio.wait_for(ready.wait(), 2)
            await session.pause()
        status = await asyncio.wait_for(session.wait(), 2)
        await session.cancel()
        rec = session.recording()
        assert status.state == rec.state
        assert rec.text == session.get_response()
        assert rec.partial == (mode != "completed")
        assert rec.failure == {"limit": "BUFFER_LIMIT", "failed": "PROVIDER_ERROR"}.get(
            mode
        )
        path = tmp_path / "r"
        rec.save(path)
        assert "secret" not in path.read_text()
        assert Recording.load(path) == rec

    asyncio.run(run())


def test_cli(tmp_path, capsys, monkeypatch):
    path = str(tmp_path / "capture.json")
    monkeypatch.setattr("sys.stdin", io.StringIO("Hi\nSECRET\n"))
    assert cli(["record", path]) == 0
    assert cli(["replay", path]) == 0
    assert "SECRET" not in capsys.readouterr().out
    assert cli(["replay", path, "--stop-at", "SECRET", "--show-text"]) == 0
    assert json.loads(capsys.readouterr().out)["text"] == "Hi\n"
    assert cli(["record", path]) == 2
    assert cli(["replay", path, "--speed", "0"]) == 2
    monkeypatch.setattr("sys.stdin", io.StringIO("n\nb\nr\nq\n"))
    assert cli(["replay", path, "--debug"]) == 0
    assert "SECRET" in capsys.readouterr().out
    assert cli(["demo-replay"]) == 0
    assert json.loads(capsys.readouterr().out)["source_calls"] == 1


def test_limits_and_invalid(tmp_path):
    with pytest.raises(BufferError):
        Recording.capture(["🙂"], max_bytes=3)
    with pytest.raises(TypeError):
        Recording.capture([b"bad"])
    assert Recording.capture([]).text == ""
    path = tmp_path / "bad.json"
    for events in [[[2, "x"], [1, "y"]], [[True, "x"]], [[3, "x"]], [[0, ""]], ["ab"]]:
        path.write_text(
            json.dumps(
                dict(
                    schema="llm-pit-stop/1",
                    events=events,
                    duration_ns=2,
                    state="COMPLETED",
                    failure=None,
                )
            )
        )
        with pytest.raises(ValueError):
            Recording.load(path)
