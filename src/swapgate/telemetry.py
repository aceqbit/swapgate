"""OpenTelemetry spans for every run, model call, tool call and gate decision.

Tracing is off unless an endpoint is configured. Langfuse accepts OTLP directly, so either set
LANGFUSE_HOST, LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY, or the standard OTEL_EXPORTER_OTLP_*
variables for any other backend.
"""

from __future__ import annotations

import base64
import os

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

_tracer = trace.get_tracer("swapgate")


def setup() -> bool:
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    e = os.environ
    if e.get("LANGFUSE_PUBLIC_KEY") and e.get("LANGFUSE_SECRET_KEY"):
        host = e.get("LANGFUSE_HOST", "https://cloud.langfuse.com").rstrip("/")
        token = base64.b64encode(
            f"{e['LANGFUSE_PUBLIC_KEY']}:{e['LANGFUSE_SECRET_KEY']}".encode()).decode()
        exporter = OTLPSpanExporter(
            endpoint=f"{host}/api/public/otel/v1/traces",
            headers={"Authorization": f"Basic {token}"})
    elif e.get("OTEL_EXPORTER_OTLP_ENDPOINT") or e.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"):
        exporter = OTLPSpanExporter()
    else:
        return False
    provider = TracerProvider(resource=Resource.create({"service.name": "swapgate"}))
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    return True


def span(name: str, attributes: dict | None = None):
    return _tracer.start_as_current_span(name, attributes=attributes)
