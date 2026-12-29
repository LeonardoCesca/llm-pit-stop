"""Local order support example. The caller owns SDK setup and shutdown."""

import argparse
import asyncio
from pathlib import Path
from importlib.metadata import version

from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import (
    ConsoleMetricExporter,
    PeriodicExportingMetricReader,
)
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from opentelemetry.sdk.trace.sampling import ALWAYS_ON

from llm_pit_stop import Guard, Recording, Benchmark, Assessment
from llm_pit_stop.otel import Telemetry


class LocalEvaluator:
    model = "synthetic"

    async def evaluate(self, checkpoint):
        return Assessment(0.99, self.model, 12, 1)


async def shadow(telemetry):
    async def lines():
        yield "Order sent.\n"

    guard = Guard.semantic(
        engine=LocalEvaluator(),
        question="Was a deadline promised?",
        telemetry=telemetry,
    )
    async with guard.wrap(lines()) as session:
        async for _ in session:
            pass


def example(telemetry, tracer):
    with tracer.start_as_current_span("order.support"):
        recording = Recording.capture(
            ["Ped", "ido enviado.", "\nI", "D: 42"], telemetry=telemetry
        )
        for marker, expected in [("ID", "Ped"), ("\nID:", "Pedido enviado.")]:
            guard = Guard.text(stop_at=marker, ignore_case=True, telemetry=telemetry)
            with guard.wrap(recording.replay(telemetry=telemetry)) as session:
                text = "".join(session)
                assert text == expected
        asyncio.run(shadow(telemetry))
        Benchmark.run(
            Path(__file__).with_name("dataset.json"),
            lambda text: "tomorrow" in text,
            telemetry=telemetry,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--otlp", action="store_true", help="Send to the configured OTLP/HTTP endpoint"
    )
    args = parser.parse_args()
    if args.otlp:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import (
            OTLPMetricExporter,
        )

        spans, metrics = OTLPSpanExporter(), OTLPMetricExporter()
    else:
        spans, metrics = ConsoleSpanExporter(), ConsoleMetricExporter()
    resource = Resource.create(
        {"service.name": "order-support", "service.version": version("llm-pit-stop")}
    )
    tp = TracerProvider(resource=resource, sampler=ALWAYS_ON)
    tp.add_span_processor(BatchSpanProcessor(spans))
    mp = MeterProvider(
        resource=resource, metric_readers=[PeriodicExportingMetricReader(metrics)]
    )
    try:
        example(
            Telemetry(tracer_provider=tp, meter_provider=mp), tp.get_tracer("orders")
        )
    finally:
        mp.shutdown()
        tp.shutdown()


if __name__ == "__main__":
    main()
