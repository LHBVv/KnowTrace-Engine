"""#23 step 1: one question is one content-free trace in a local JSONL file."""

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_library import until
from test_persistent_index import FakeFactory, SyntheticEmbedding, make_snapshot
from test_qa_api import FakeGateway

from kb_agent.api.app import create_app
from kb_agent.config import LocalSettings
from kb_agent.observability import tracing
from kb_agent.retrieval.library import LibraryRetriever
from kb_agent.retrieval.persistent import IndexStore
from kb_agent.retrieval.runtime import RetrievalRuntime

# Self-made text; no real issuer.
TEXTS = ("自编公司2025年营业收入55亿元。", "报销流程由负责人审批。")
QUESTION = "自编公司2025年营业收入是多少？"


@pytest.fixture(autouse=True)
def fresh_provider():
    tracing.shutdown()
    yield
    tracing.shutdown()


def ask(tmp_path, monkeypatch, mode):
    settings = LocalSettings(data_dir=tmp_path, rerank_enabled=False, tracing=mode)
    embedding = SyntheticEmbedding()
    indexes = IndexStore(tmp_path, client_factory=FakeFactory())
    indexes.build(make_snapshot(tmp_path, embedding, texts=TEXTS), embedding).close()
    monkeypatch.setattr("kb_agent.qa.pipeline.model_fingerprint", lambda *a: embedding.fingerprint)
    retriever = LibraryRetriever(settings, embedder=embedding, indexes=indexes)
    worker = RetrievalRuntime(
        settings, corpus="library", factory=lambda _: retriever, timeout_seconds=8
    )
    app = create_app(settings, worker=worker, gateway=FakeGateway(), corpus="library")
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        until(lambda: client.get("/ready").status_code == 200)
        response = client.post("/qa", json={"question": QUESTION})
        assert response.status_code == 200, response.text
        return response.json()["request_id"], tmp_path / "traces" / "spans.jsonl"


def test_a_question_is_one_trace_of_its_steps_and_model_call(tmp_path, monkeypatch):
    request_id, path = ask(tmp_path, monkeypatch, "file")
    spans = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    mine = [s for s in spans if s["attributes"].get("run_id") == request_id]
    root = next(s for s in mine if s["name"] == "qa.answer")
    trace = [s for s in spans if s["trace_id"] == root["trace_id"]]
    names = {s["name"] for s in trace}
    assert {"qa.retrieval", "qa.payload", "qa.generation", "qa.citation"} <= names
    assert "llm.generation" in names
    assert root["parent_id"] is None and root["status"] == "UNSET"
    assert all(s["parent_id"] is not None for s in trace if s is not root)
    model = next(s for s in trace if s["name"] == "llm.generation")
    # The fake gateway reports no provider usage: like the run record, the span has no counts.
    assert model["attributes"]["provider"] and "input_tokens" not in model["attributes"]
    # Content-free: no question, document text or answer in any span.
    raw = path.read_text(encoding="utf-8")
    assert "营业收入" not in raw and "自编" not in raw and "审批" not in raw
    allowed = tracing.ATTRIBUTES
    assert all(set(s["attributes"]) <= allowed for s in spans)


def test_tracing_off_writes_nothing(tmp_path, monkeypatch):
    _, path = ask(tmp_path, monkeypatch, "off")
    assert not path.exists()


def test_a_failed_span_keeps_only_its_code():
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracing._provider = provider

    class Coded(Exception):
        code = "LLM_TIMEOUT"

    with pytest.raises(Coded), tracing.span("qa.generation", question="不能记录", run_id="r"):
        raise Coded("问题原文不能进追踪")
    [span] = exporter.get_finished_spans()
    assert span.status.status_code.name == "ERROR"
    assert dict(span.attributes or {}) == dict(run_id="r", error_code="LLM_TIMEOUT")
    assert not span.events  # no exception event, so no message


def test_extract_reads_only_the_trace_context_and_attached_joins_it():
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    header = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
    assert tracing.extract([("traceparent", header)]) is None  # tracing off: nothing read
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracing._provider = provider
    assert tracing.extract([("authorization", "Bearer x")]) is None
    parent = tracing.extract([("Authorization", "Bearer x"), ("TraceParent", header)])
    with tracing.attached(parent), tracing.span("qa.answer", run_id="r"):
        pass
    with tracing.span("qa.answer", run_id="s"):
        pass
    joined, alone = exporter.get_finished_spans()
    assert format(joined.context.trace_id, "032x") == "4bf92f3577b34da6a3ce929d0e0e4736"
    assert alone.parent is None


def test_otlp_mode_batches_to_the_configured_collector_without_blocking(tmp_path):
    settings = LocalSettings(
        data_dir=tmp_path, tracing="otlp", tracing_endpoint="http://127.0.0.1:4317"
    )
    provider = tracing.configure(settings)
    assert provider is not None and tracing.configure(settings) is provider
    processors = provider._active_span_processor._span_processors
    assert [type(p).__name__ for p in processors] == ["BatchSpanProcessor"]
    assert not (tmp_path / "traces").exists()
    with pytest.raises(ValueError):
        LocalSettings(data_dir=tmp_path, tracing="otlp", tracing_endpoint="file:///x")


def test_a_reports_sections_trace_under_the_report(tmp_path):
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from kb_agent.workflows.report import ReportWorkflow

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracing._provider = provider

    class Engine:
        def write(self, question):
            with tracing.span("qa.answer", run_id="q"):
                return dict(status="insufficient", claims=[], missing_info=["无"])

    with ReportWorkflow(Engine(), tmp_path / "cp.sqlite") as flow:
        flow.start("rep", "自编公司")
    spans = exporter.get_finished_spans()
    [report] = [s for s in spans if s.name == "report.start"]
    sections = [s for s in spans if s.name == "qa.answer"]
    assert len(sections) == 4
    assert all(s.context.trace_id == report.context.trace_id for s in sections)


def test_the_last_configuration_decides_and_off_turns_tracing_off(tmp_path):
    first = tracing.configure(LocalSettings(data_dir=tmp_path / "a", tracing="file"))
    assert first is not None
    assert tracing.configure(LocalSettings(data_dir=tmp_path / "a", tracing="file")) is first
    second = tracing.configure(LocalSettings(data_dir=tmp_path / "b", tracing="file"))
    assert second is not None and second is not first
    assert tracing.configure(LocalSettings(data_dir=tmp_path, tracing="off")) is None
    with tracing.span("qa.answer", run_id="r") as current:
        assert current is None


def test_a_steps_own_code_is_not_replaced_by_the_exceptions():
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracing._provider = provider

    class Coded(Exception):
        code = "LLM_TIMEOUT"

    with pytest.raises(Coded), tracing.span("qa.generation") as current:
        tracing.fail(current, "GENERATION_FAILED")
        raise Coded()
    [span] = exporter.get_finished_spans()
    assert dict(span.attributes or {})["error_code"] == "GENERATION_FAILED"
