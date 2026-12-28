"""Isolated wheel worker. The orchestrator runs this file with python -I."""

import asyncio
import gc
from importlib import metadata
import json
from pathlib import Path
import sys
from time import perf_counter_ns
import tracemalloc

import llm_pit_stop
from llm_pit_stop import Assessment, Guard, RecordLimit


class Source:
    def __init__(self, chunks):
        self.chunks = iter(chunks)
        self.reads = self.closes = 0
        self.arrived = self.last_arrived = None

    def __aiter__(self):
        return self

    async def __anext__(self):
        result = next(self.chunks, None)
        if result is None:
            raise StopAsyncIteration
        self.last_arrived = perf_counter_ns()
        if self.arrived is None:
            self.arrived = self.last_arrived
        self.reads += 1
        return result

    async def aclose(self):
        self.closes += 1


class FixtureEngine:
    model = "local-perf-fixture"

    def __init__(self, stop):
        self.stop = stop

    async def evaluate(self, checkpoint):
        return Assessment(float(checkpoint.index == self.stop), self.model)


def materialize(path, count, stop, shape):
    accepted = {"normal": count, "early": 0, "middle": count // 2, "late": count - 1}[stop]
    unit = "{}\r\n" if path == "jsonl" else "x\r\n"
    data = unit * count
    if path == "text" and stop != "normal":
        offset = accepted * len(unit)
        data = data[:offset] + "!" + data[offset + 1:]
    if shape == "block":
        chunks = (data,)
    else:
        width = 127 if shape == "fixed" else 30 * len(unit) - 1
        if shape == "split" and len(data) <= width:
            width = len(unit) - 1
        chunks = tuple(data[i:i + width] for i in range(0, len(data), width))
    return chunks, unit, accepted


async def exercise(path, count, stop, chunks, unit, accepted):
    source = Source(chunks)
    if path == "text":
        guard = Guard.text(stop_at="!")
    elif path == "jsonl":
        guard = Guard.jsonl(rules=[] if stop == "normal" else [RecordLimit(accepted)])
    else:
        guard = Guard.semantic(engine=FixtureEngine(0 if stop == "normal" else accepted + 1),
                               question="Does this fixture reach its terminal unit?",
                               max_checks=count, mode="enforce", action="CANCEL")
    first = None
    delivered = 0
    start = perf_counter_ns()
    async with guard.awrap(source) as session:
        async for part in session:
            now = perf_counter_ns()
            if first is None:
                first = now
            if path == "text":
                delivered += len(part)
            else:
                delivered += 1
                if part != ({} if path == "jsonl" else unit):
                    raise ValueError("unexpected delivered unit")
    end = perf_counter_ns()
    expected = accepted * len(unit) if path == "text" else accepted
    report = session.report
    stopped = report.state == "CANCELLED"
    if delivered != expected or source.closes != 1 or stopped != (stop != "normal"):
        raise ValueError("workload output or cleanup differs")
    if path == "text" and stopped:
        marker = accepted * len(unit)
        if report.marker_span != (marker, marker + 1):
            raise ValueError("marker position differs")
    consumed = len(chunks)
    if stop != "normal":
        delimiter = 0 if path == "text" else len(unit) - 1
        offset = accepted * len(unit) + delimiter
        consumed = 1 if len(chunks) == 1 else offset // len(chunks[0]) + 1
    if source.reads != consumed:
        raise ValueError("workload requested an unexpected block")
    return {
        "first_ms": (first - start) / 1e6 if first is not None else None,
        "first_unit_ms": (first - source.arrived) / 1e6 if first is not None else None,
        "terminal_unit_ms": (end - source.last_arrived) / 1e6,
        "evaluator_ms": report.evaluator_ms if path == "semantic" else None,
        "session_ms": (end - start) / 1e6, "delivered": accepted, "reads": source.reads,
    }


async def concurrent(count):
    class ConcurrentFixture:
        model = "local-perf-fixture"

        def __init__(self):
            self.active = set()

        async def evaluate(self, checkpoint):
            if checkpoint.context in self.active:
                raise ValueError("concurrent evaluation inside one session")
            self.active.add(checkpoint.context)
            try:
                await asyncio.sleep(0)
                if checkpoint.text != f"{checkpoint.context}-{checkpoint.index}":
                    raise ValueError("case mixed across sessions")
                return Assessment(float(checkpoint.index == 2), self.model)
            finally:
                self.active.remove(checkpoint.context)

    engine = ConcurrentFixture()

    async def one(i):
        chunks = tuple(f"{i}-{index}\n" for index in range(1, 4))
        stream = Source(chunks)
        guard = Guard.semantic(engine=engine, context=str(i), question="Synthetic concurrency check?",
                               max_checks=3, mode="enforce", action="PAUSE")
        async with guard.awrap(stream) as session:
            before = [value async for value in session]
            if before != [chunks[0]] or stream.reads != 2 or session.report.state != "PAUSED":
                raise ValueError("unexpected output before discard")
            await session.resume(resolution="discard")
            after = [value async for value in session]
        if after != [chunks[2]] or stream.closes != 1 or session.report.calls_attempted != 3:
            raise ValueError("unexpected output or cleanup after discard")

    already = set(asyncio.all_tasks())
    start = perf_counter_ns()
    await asyncio.gather(*(one(index) for index in range(count)))
    if set(asyncio.all_tasks()) != already or engine.active:
        raise ValueError("orphaned task or assessment")
    return {"sessions": count, "session_ms": (perf_counter_ns() - start) / 1e6}


def dispatch(payload, runner):
    if payload["command"] == "metadata":
        return {"version": metadata.version("llm-pit-stop"), "path": str(Path(llm_pit_stop.__file__).resolve()),
                "python": sys.version, "dependencies": {d.metadata["Name"]: d.version for d in metadata.distributions()}}
    if payload["command"] == "concurrency":
        return runner.run(concurrent(payload["sessions"]))
    path, count, stop, shape = payload["scenario"]
    chunks, unit, accepted = materialize(path, count, stop, shape)
    memory = payload["command"] == "memory"
    if memory:
        gc.collect()
        tracemalloc.start()
    try:
        sample = runner.run(exercise(path, count, stop, chunks, unit, accepted))
        if memory:
            sample["peak_bytes"] = tracemalloc.get_traced_memory()[1]
        return sample
    finally:
        if memory:
            tracemalloc.stop()


def main():
    with asyncio.Runner() as runner:
        for request in sys.stdin:
            try:
                reply = {"result": dispatch(json.loads(request), runner)}
            except Exception as error:
                reply = {"error": str(error)}
            print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    main()
