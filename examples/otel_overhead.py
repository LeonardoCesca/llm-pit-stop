"""Offline paired timings. Rotate modes to reduce warm-up and ordering bias."""

import argparse
import json
from contextlib import ExitStack
from statistics import median
from time import perf_counter_ns

from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased

from llm_pit_stop import Guard
from llm_pit_stop.otel import Telemetry


class CountSpans(SpanExporter):
    def __init__(self):
        self.count = 0

    def export(self, spans):
        self.count += len(spans)
        return SpanExportResult.SUCCESS


def modes(stack, rates):
    guards = {"off": Guard.text(stop_at="[END]")}
    for rate in [None, *rates]:
        reader = InMemoryMetricReader()
        mp = MeterProvider(metric_readers=[reader])
        stack.callback(mp.shutdown)
        if rate is None:
            label = "metrics"
            telemetry = Telemetry(meter_provider=mp, traces=False)
        else:
            label = f"traces_{rate:g}"
            tp = TracerProvider(sampler=ParentBased(TraceIdRatioBased(rate)))
            stack.callback(tp.shutdown)
            exporter = CountSpans()
            tp.add_span_processor(BatchSpanProcessor(exporter))
            telemetry = Telemetry(tracer_provider=tp, meter_provider=mp)
        guards[label] = Guard.text(stop_at="[END]", telemetry=telemetry)
    return guards


def run(guards, count, rounds=30, batch=8):
    data = ["order ready "] * count
    samples = {label: [] for label in guards}
    order = list(guards)
    for i in range(rounds + 2):
        order = order[1:] + order[:1]
        for label in order:
            guard = guards[label]
            start = perf_counter_ns()
            for _ in range(batch):
                list(guard.wrap(data))
            elapsed = (perf_counter_ns() - start) / (1000 * batch)
            if i >= 2:
                samples[label].append(elapsed)
    off = median(samples["off"])
    for label, values in samples.items():
        if label == "off":
            continue
        on = median(values)
        print(
            json.dumps(
                dict(
                    chunks=count,
                    mode=label,
                    off_us=round(off, 2),
                    on_us=round(on, 2),
                    overhead_pct=round(100 * (on / off - 1), 2),
                )
            ),
            flush=True,
        )


def verify_sampling(rates, sessions):
    """Count actual exported roots separately from the timed workload."""
    for rate in rates:
        with ExitStack() as stack:
            reader = InMemoryMetricReader()
            mp = MeterProvider(metric_readers=[reader])
            stack.callback(mp.shutdown)
            tp = TracerProvider(sampler=ParentBased(TraceIdRatioBased(rate)))
            stack.callback(tp.shutdown)
            exporter = CountSpans()
            tp.add_span_processor(SimpleSpanProcessor(exporter))
            observer = Telemetry(tracer_provider=tp, meter_provider=mp)
            guard = Guard.text(stop_at="[END]", telemetry=observer)
            for _ in range(sessions):
                list(guard.wrap(["ok"]))
            total = sum(
                point.value
                for resource in reader.get_metrics_data().resource_metrics
                for scope in resource.scope_metrics
                for metric in scope.metrics
                if metric.name == "llm_pit_stop.sessions"
                for point in metric.data.data_points
            )
            print(
                json.dumps(
                    dict(
                        rate=rate,
                        sessions=sessions,
                        exported=exporter.count,
                        measured=total,
                    )
                ),
                flush=True,
            )
            if total != sessions or (
                rate in (0, 1) and exporter.count != sessions * rate
            ):
                raise RuntimeError("Unexpected sample or metric count")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--rates", nargs="+", type=float, default=[0, 0.01, 0.1, 0.5, 1]
    )
    parser.add_argument("--chunks", nargs="+", type=int, default=[8, 256, 1024])
    parser.add_argument(
        "--verify-sampling",
        type=int,
        metavar="SESSIONS",
        help="Count exported spans instead of timing sessions",
    )
    args = parser.parse_args()
    if any(not 0 <= r <= 1 for r in args.rates) or any(n < 1 for n in args.chunks):
        parser.error("rates must be in [0,1] and chunk counts must be positive")
    if args.verify_sampling is not None:
        if args.verify_sampling < 1:
            parser.error("sessions must be positive")
        verify_sampling(args.rates, args.verify_sampling)
        return
    with ExitStack() as stack:
        guards = modes(stack, args.rates)
        for count in args.chunks:
            run(guards, count)


if __name__ == "__main__":
    main()
