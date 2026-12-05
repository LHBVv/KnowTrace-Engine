"""K8 (#23) step 1: OpenTelemetry spans for the engine, content-free, to a local JSONL file.

Off by default (setting ``tracing``). With ``tracing = "file"`` a question becomes one trace:
a ``qa.answer`` span, a child span for every diagnostic step (``qa.retrieval``,
``qa.payload``, ``qa.generation``, ``qa.citation``) and one for every model call
(``llm.<stage>``) with provider, model and the reported token counts. Attributes come from a
fixed allowlist (ids, stage names, error codes, counts), the same vocabulary as the anonymous
diagnostic log: never a question, an answer, a quote or an exception message. Spans are
written to ``<data_dir>/traces/spans.jsonl``, or with ``tracing = "otlp"`` batched to an
OpenTelemetry collector at ``tracing_endpoint`` (gRPC OTLP; Jaeger, Tempo and the
OpenTelemetry Collector all accept it).

Across services (step 2): a gRPC caller that sends a W3C ``traceparent`` (and ``tracestate``)
in its metadata gets the engine's spans in its own trace; ``extract`` reads only those two
keys and ``attached`` makes the context current in the thread that answers.

The provider is this module's own, not OpenTelemetry's process-global one. It is still
one per process: the last app configured decides (mode, file or endpoint), and an app
configured with tracing off turns it off.
"""

import json
import threading
from contextlib import contextmanager
from pathlib import Path

from opentelemetry import context as otel_context
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import Status, StatusCode
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

SERVICE = "knowtrace-engine"
ATTRIBUTES = {
    "run_id",
    "component",
    "stage",
    "strategy",
    "corpus",
    "error_code",
    "provider",
    "model",
    "input_tokens",
    "output_tokens",
    "evidence_count",
}

_provider: TracerProvider | None = None
_configured = None
_lock = threading.Lock()
_PROPAGATOR = TraceContextTextMapPropagator()
CONTEXT_KEYS = ("traceparent", "tracestate")


def _clean(attributes):
    return {
        key: value
        for key, value in attributes.items()
        if key in ATTRIBUTES and type(value) in (str, int, bool) and value is not None
    }


class JsonlExporter(SpanExporter):
    """One JSON line per finished span; the attributes were filtered when they were set."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def export(self, spans):
        lines = []
        for span in spans:
            context = span.get_span_context()
            parent = span.parent
            lines.append(
                json.dumps(
                    dict(
                        name=span.name,
                        trace_id=format(context.trace_id, "032x") if context else None,
                        span_id=format(context.span_id, "016x") if context else None,
                        parent_id=format(parent.span_id, "016x") if parent else None,
                        start_ns=span.start_time,
                        end_ns=span.end_time,
                        duration_ms=round((span.end_time - span.start_time) / 1e6, 3)
                        if span.start_time and span.end_time
                        else None,
                        status=span.status.status_code.name,
                        attributes=_clean(dict(span.attributes or {})),
                    ),
                    ensure_ascii=True,
                )
            )
        try:
            with self._lock, self.path.open("a", encoding="utf-8", newline="\n") as stream:
                stream.write("".join(line + "\n" for line in lines))
        except OSError:
            # Tracing must never change a business result.
            return SpanExportResult.FAILURE
        return SpanExportResult.SUCCESS

    def shutdown(self):
        return None


def configure(settings):
    """Trace this process as the settings say; the same settings again change nothing."""
    global _provider, _configured
    mode = getattr(settings, "tracing", "off")
    target = (
        str(Path(settings.data_dir) / "traces" / "spans.jsonl")
        if mode == "file"
        else getattr(settings, "tracing_endpoint", None)
        if mode == "otlp"
        else None
    )
    with _lock:
        if (mode, target) != _configured and _provider is not None:
            _provider.shutdown()
            _provider = None
        _configured = (mode, target)
        if mode not in {"file", "otlp"}:
            return None
        if _provider is None:
            provider = TracerProvider(resource=Resource.create({"service.name": SERVICE}))
            if mode == "file":
                path = Path(settings.data_dir) / "traces" / "spans.jsonl"
                provider.add_span_processor(SimpleSpanProcessor(JsonlExporter(path)))
            else:
                from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
                    OTLPSpanExporter,
                )

                endpoint = settings.tracing_endpoint
                exporter = OTLPSpanExporter(
                    endpoint=endpoint, insecure=endpoint.startswith("http://")
                )
                # Batched: a slow or absent collector never holds up a question.
                provider.add_span_processor(BatchSpanProcessor(exporter))
            _provider = provider
        return _provider


def shutdown():
    global _provider, _configured
    with _lock:
        if _provider is not None:
            _provider.shutdown()
            _provider = None
        _configured = None


@contextmanager
def span(name, **attributes):
    """A child of the current span (a new trace when there is none); no-op when off."""
    provider = _provider
    if provider is None:
        yield None
        return
    tracer = provider.get_tracer("kb_agent")
    with tracer.start_as_current_span(
        name,
        attributes=_clean(attributes),
        record_exception=False,  # an exception message may quote a question or a document
        set_status_on_exception=False,
    ) as current:
        try:
            yield current
        except BaseException as exc:
            code = getattr(exc, "code", None)
            # A code the caller already set (a diagnostic step's own vocabulary) stays.
            known = "error_code" in (getattr(current, "attributes", None) or {})
            fail(current, None if known or type(code) is not str else code)
            raise


def extract(metadata):
    """The caller's W3C trace context from gRPC metadata pairs, or None when it sent none."""
    if _provider is None:
        return None
    carrier = {}
    for key, value in metadata or ():
        if type(key) is str and key.lower() in CONTEXT_KEYS and type(value) is str:
            carrier[key.lower()] = value[:512]
    if "traceparent" not in carrier:
        return None
    return _PROPAGATOR.extract(carrier)


@contextmanager
def attached(parent):
    """Make a caller's context current in this thread (spans then join its trace)."""
    if parent is None:
        yield
        return
    token = otel_context.attach(parent)
    try:
        yield
    finally:
        otel_context.detach(token)


def annotate(current, **attributes):
    if current is not None:
        current.set_attributes(_clean(attributes))


def fail(current, code=None):
    if current is not None:
        current.set_status(Status(StatusCode.ERROR))
        if code is not None:
            annotate(current, error_code=code)
