"""Offline paired timing. Include short sessions to expose fixed instrumentation cost."""

from statistics import median
from time import perf_counter_ns
import json
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.sampling import ALWAYS_ON
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from llm_pit_stop import Guard
from llm_pit_stop.otel import Telemetry


class Discard(SpanExporter):
    def export(self, spans):
        return SpanExportResult.SUCCESS


def run(telemetry, count):
    data = ["order ready "] * count
    guards = [
        Guard.text(stop_at="[END]", telemetry=option) for option in (None, telemetry)
    ]
    samples = [[], []]
    for i in range(32):
        for j in (i % 2, 1 - i % 2):
            start = perf_counter_ns()
            for _ in range(8):
                list(guards[j].wrap(data))
            if i >= 2:
                samples[j].append((perf_counter_ns() - start) / 8000)
    off, on = map(median, samples)
    print(
        json.dumps(
            dict(
                chunks=count,
                off_us=round(off, 2),
                on_us=round(on, 2),
                overhead_pct=round(100 * (on / off - 1), 2),
            )
        )
    )


if __name__ == "__main__":
    tp = TracerProvider(sampler=ALWAYS_ON)
    tp.add_span_processor(BatchSpanProcessor(Discard()))
    mp = MeterProvider(metric_readers=[InMemoryMetricReader()])
    try:
        telemetry = Telemetry(tracer_provider=tp, meter_provider=mp)
        for count in (8, 256, 1024):
            run(telemetry, count)
    finally:
        tp.shutdown()
        mp.shutdown()
