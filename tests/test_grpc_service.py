"""In-process engine gRPC server: auth, scope, Retrieve mapping and fixed error details."""

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import grpc
import pytest
from grpc_health.v1 import health_pb2, health_pb2_grpc
from grpc_status import rpc_status

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_retrieval_runtime import library as library_fixture
from test_retrieval_runtime import runtime as runtime_fixture

from kb_agent.config import LocalSettings
from kb_agent.domain.evidence import SourceReference
from kb_agent.grpc_service import sources
from kb_agent.grpc_service.server import SERVICE, EngineServer, ServerConfigError
from knowtrace.engine.v1 import engine_pb2, engine_pb2_grpc

library, runtime = library_fixture, runtime_fixture
# Short on purpose: the repository guard treats any quoted value of 8+ characters assigned
# to a name containing TOKEN as a suspected credential.
TOKEN = "svc-ok"
WS, KB = "ws-test", "kb-test"
KIND = engine_pb2.SourceKind
SERVING, NOT_SERVING = (
    health_pb2.HealthCheckResponse.SERVING,
    health_pb2.HealthCheckResponse.NOT_SERVING,
)


def scoped_settings(worker, **overrides):
    return LocalSettings(
        data_dir=worker.settings.data_dir,
        rerank_enabled=False,
        grpc_workspace_id=WS,
        grpc_knowledge_base_id=KB,
        **overrides,
    )


@pytest.fixture
def engine(runtime, monkeypatch):
    worker, _ = runtime
    monkeypatch.setenv("KNOWTRACE_ENGINE_TOKEN", TOKEN)
    server = EngineServer(scoped_settings(worker), worker, port=0)
    port = server.start()
    server.set_ready(True)
    channel = grpc.insecure_channel(f"127.0.0.1:{port}")
    try:
        yield server, engine_pb2_grpc.EngineServiceStub(channel), channel
    finally:
        channel.close()
        server.stop(0)


def auth(token=TOKEN):
    return [("authorization", f"Bearer {token}")]


def failure(call):
    """Status code and EngineError detail of a failed call; message must repeat the code."""
    with pytest.raises(grpc.RpcError) as info:
        call()
    error = info.value
    status = rpc_status.from_call(error)
    detail = engine_pb2.EngineError()
    assert status is not None and len(status.details) == 1
    assert status.details[0].Unpack(detail)
    assert error.details() == detail.code == status.message
    return error.code(), detail


def retrieve_request(**overrides):
    values = dict(
        request_id="req-1", workspace_id=WS, knowledge_base_ids=[KB], query="自编库存要求", top_k=0
    )
    return engine_pb2.RetrieveRequest(**(values | overrides))


def test_health_is_open_and_follows_readiness(engine):
    server, _, channel = engine
    health = health_pb2_grpc.HealthStub(channel)
    assert health.Check(health_pb2.HealthCheckRequest(service=SERVICE)).status == SERVING
    assert health.Check(health_pb2.HealthCheckRequest(service="")).status == SERVING
    server.set_ready(False)
    assert health.Check(health_pb2.HealthCheckRequest(service=SERVICE)).status == NOT_SERVING


def test_missing_and_wrong_tokens_are_refused_on_unary_and_streaming_methods(engine):
    _, stub, _ = engine
    code, detail = failure(lambda: stub.Retrieve(retrieve_request()))
    assert code == grpc.StatusCode.UNAUTHENTICATED
    assert (detail.code, detail.request_id) == ("AUTH_REQUIRED", "")
    code, detail = failure(lambda: stub.Retrieve(retrieve_request(), metadata=auth("other")))
    assert (code, detail.code) == (grpc.StatusCode.UNAUTHENTICATED, "AUTH_REQUIRED")
    code, detail = failure(
        lambda: stub.Retrieve(retrieve_request(), metadata=[("authorization", "Basic " + TOKEN)])
    )
    assert (code, detail.code) == (grpc.StatusCode.UNAUTHENTICATED, "AUTH_REQUIRED")
    code, detail = failure(
        lambda: list(
            stub.Answer(engine_pb2.AnswerRequest(request_id="a-1"), metadata=auth("other"))
        )
    )
    assert (code, detail.code) == (grpc.StatusCode.UNAUTHENTICATED, "AUTH_REQUIRED")


def test_token_rotation_takes_effect_without_restart(engine, monkeypatch):
    _, stub, _ = engine
    monkeypatch.setenv("KNOWTRACE_ENGINE_TOKEN", "rotated")
    code, _ = failure(lambda: stub.Retrieve(retrieve_request(), metadata=auth()))
    assert code == grpc.StatusCode.UNAUTHENTICATED
    assert stub.Retrieve(retrieve_request(), metadata=auth("rotated"), timeout=30).request_id


def test_scope_and_argument_checks_use_fixed_codes(engine):
    _, stub, _ = engine
    code, detail = failure(
        lambda: stub.Retrieve(retrieve_request(request_id="bad id!"), metadata=auth())
    )
    assert code == grpc.StatusCode.INVALID_ARGUMENT
    assert (detail.code, detail.request_id) == ("INVALID_ARGUMENT", "")
    code, detail = failure(
        lambda: stub.Retrieve(retrieve_request(workspace_id="other"), metadata=auth())
    )
    assert (code, detail.code, detail.request_id) == (
        grpc.StatusCode.NOT_FOUND,
        "NOT_FOUND",
        "req-1",
    )
    code, detail = failure(
        lambda: stub.Retrieve(retrieve_request(knowledge_base_ids=[KB, "kb-2"]), metadata=auth())
    )
    assert (code, detail.code) == (grpc.StatusCode.NOT_FOUND, "NOT_FOUND")
    code, detail = failure(
        lambda: stub.Retrieve(retrieve_request(knowledge_base_ids=[]), metadata=auth())
    )
    assert detail.code == "NOT_FOUND"
    code, detail = failure(lambda: stub.Retrieve(retrieve_request(top_k=21), metadata=auth()))
    assert (code, detail.code) == (grpc.StatusCode.INVALID_ARGUMENT, "INVALID_ARGUMENT")
    code, detail = failure(lambda: stub.Retrieve(retrieve_request(query="   "), metadata=auth()))
    assert (code, detail.code) == (grpc.StatusCode.INVALID_ARGUMENT, "INVALID_ARGUMENT")


def test_retrieve_returns_ranked_chunks_with_hashes_and_without_paths(engine):
    server, stub, _ = engine
    response = stub.Retrieve(retrieve_request(), metadata=auth(), timeout=30)
    assert response.request_id == "req-1" and 1 <= len(response.chunks) <= 5
    for chunk in response.chunks:
        assert chunk.chunk_id.startswith("c_") and chunk.text.strip()
        assert re.fullmatch(r"[0-9a-f]{64}", chunk.source.text_sha256)
        assert chunk.source.document_id and chunk.source.location_text
        assert not chunk.HasField("score")  # Scores arrive with a later step.
    payload = response.SerializeToString()
    assert str(server.worker.settings.data_dir).encode("utf-8") not in payload
    narrower = stub.Retrieve(retrieve_request(request_id="req-2", top_k=2), metadata=auth())
    assert len(narrower.chunks) <= 2
    assert [c.chunk_id for c in narrower.chunks] == [c.chunk_id for c in response.chunks][
        : len(narrower.chunks)
    ]


def test_not_ready_busy_and_unimplemented_import_methods(engine):
    server, stub, _ = engine
    servicer = server.servicer
    worker, busy = servicer.worker, servicer.busy
    try:
        servicer.worker = SimpleNamespace(ready=False)
        code, detail = failure(lambda: stub.Retrieve(retrieve_request(), metadata=auth()))
        assert (code, detail.code) == (grpc.StatusCode.UNAVAILABLE, "ENGINE_UNAVAILABLE")
        servicer.worker, servicer.busy = worker, lambda: True
        code, detail = failure(lambda: stub.Retrieve(retrieve_request(), metadata=auth()))
        assert (code, detail.code) == (grpc.StatusCode.RESOURCE_EXHAUSTED, "ENGINE_BUSY")
    finally:
        servicer.worker, servicer.busy = worker, busy
    calls = [
        lambda: stub.SubmitImport(
            engine_pb2.SubmitImportRequest(request_id="r-1"), metadata=auth()
        ),
        lambda: stub.GetImport(engine_pb2.GetImportRequest(request_id="r-1"), metadata=auth()),
        lambda: stub.StopImport(engine_pb2.StopImportRequest(request_id="r-1"), metadata=auth()),
        lambda: stub.ResumeImport(
            engine_pb2.ResumeImportRequest(request_id="r-1"), metadata=auth()
        ),
        lambda: stub.DeleteDocumentVersion(
            engine_pb2.DeleteDocumentVersionRequest(request_id="r-1"), metadata=auth()
        ),
    ]
    for call in calls:
        code, detail = failure(call)
        assert (code, detail.code, detail.request_id) == (
            grpc.StatusCode.UNIMPLEMENTED,
            "NOT_IMPLEMENTED",
            "r-1",
        )
    code, detail = failure(
        lambda: stub.GetImport(engine_pb2.GetImportRequest(request_id="bad id"), metadata=auth())
    )
    assert (code, detail.request_id) == (grpc.StatusCode.UNIMPLEMENTED, "")
    # Without a QA pipeline, Answer and GetRun still check scope and arguments first.
    question = engine_pb2.AnswerRequest(
        request_id="r-1", workspace_id=WS, knowledge_base_ids=[KB], question="自编问题"
    )
    code, detail = failure(lambda: list(stub.Answer(question, metadata=auth())))
    assert (code, detail.code) == (grpc.StatusCode.UNAVAILABLE, "ENGINE_UNAVAILABLE")
    read = engine_pb2.GetRunRequest(request_id="r-1", workspace_id=WS, target_request_id="a-1")
    code, detail = failure(lambda: stub.GetRun(read, metadata=auth()))
    assert (code, detail.code, detail.request_id) == (
        grpc.StatusCode.NOT_FOUND,
        "NOT_FOUND",
        "r-1",
    )


def test_plaintext_is_loopback_only_and_scope_is_required(runtime):
    worker, _ = runtime
    with pytest.raises(ServerConfigError) as info:
        EngineServer(LocalSettings(data_dir=worker.settings.data_dir, rerank_enabled=False), worker)
    assert info.value.code == "GRPC_SCOPE_REQUIRED"
    server = EngineServer(scoped_settings(worker, grpc_host="0.0.0.0"), worker, port=0)
    try:
        with pytest.raises(ServerConfigError) as info:
            server.start()
        assert info.value.code == "GRPC_TLS_REQUIRED"
    finally:
        server.server.stop(0)


def reference(**overrides):
    values = dict(source_id="d" * 32, source="x", location="第 3 页", record_text_sha256="e" * 64)
    return SourceReference(**(values | overrides))


def test_source_kinds_and_positions_follow_file_type_and_location():
    page = sources.source_message(
        {"source": "a.pdf", "location": "第 3 页"}, reference(source="a.pdf", page=3)
    )
    assert page.kind == KIND.SOURCE_KIND_PDF_PAGE and page.page == 3
    assert not page.HasField("table") and not page.HasField("object_index")
    assert (page.document_id, page.text_sha256, page.location_text) == (
        "d" * 32,
        "e" * 64,
        "第 3 页",
    )

    location = "第 3 页，表 2，R5C1:R5C4"
    row = sources.source_message(
        {
            "source": "a.pdf",
            "location": location,
            "pdf_table_number": 2,
            "pdf_row": 5,
            "pdf_table_columns": 4,
            "pdf_table_context": json.dumps(
                {"unit": "万元", "period": "2024年度", "title": "主要会计数据", "basis": ""}
            ),
        },
        reference(source="a.pdf", location=location, page=3),
    )
    assert row.kind == KIND.SOURCE_KIND_PDF_TABLE_ROW and row.table.table_index == 2
    assert row.table.row_range == engine_pb2.CellRange(
        first_row=5, first_column=1, last_row=5, last_column=4
    )
    assert (row.table.unit, row.table.period, row.table.title) == (
        "万元",
        "2024年度",
        "主要会计数据",
    )
    assert not row.table.HasField("basis")

    chart = sources.source_message(
        {"source": "b.pptx", "location": "第 7 页，图表 2"},
        reference(source="b.pptx", location="第 7 页，图表 2", page=7),
    )
    assert (chart.kind, chart.object_index, chart.page) == (KIND.SOURCE_KIND_PPT_CHART, 2, 7)
    notes = sources.source_message(
        {"source": "b.pptx", "location": "第 7 页，演讲者备注"},
        reference(source="b.pptx", location="第 7 页，演讲者备注", page=7),
    )
    assert notes.kind == KIND.SOURCE_KIND_PPT_NOTES and not notes.HasField("object_index")
    slide = sources.source_message({"source": "b.pptx", "location": "第 7 页"}, reference())
    assert slide.kind == KIND.SOURCE_KIND_PPT_SLIDE

    sheet = sources.source_message(
        {"source": "c.xlsx", "location": "'Sheet1'!B2:D2"},
        reference(
            source="c.xlsx", location="'Sheet1'!B2:D2", worksheet="Sheet1", cell_range="B2:D2"
        ),
    )
    assert sheet.kind == KIND.SOURCE_KIND_EXCEL_RANGE and sheet.worksheet == "Sheet1"
    assert sheet.cell_range == engine_pb2.CellRange(
        first_row=2, first_column=2, last_row=2, last_column=4
    )

    table = sources.source_message({"source": "d.docx", "location": "正文表格 4"}, reference())
    assert (table.kind, table.object_index) == (KIND.SOURCE_KIND_DOCX_TABLE, 4)
    paragraph = sources.source_message({"source": "d.docx", "location": "正文段落 12"}, reference())
    assert (paragraph.kind, paragraph.object_index) == (KIND.SOURCE_KIND_DOCX_PARAGRAPH, 12)
    assert sources.source_kind({"source": "e.md", "location": "全文"}) == KIND.SOURCE_KIND_TEXT
    assert sources.source_kind({"source": "synthetic", "location": "第1段"}) == (
        KIND.SOURCE_KIND_UNSPECIFIED
    )


def test_cell_range_parsing_covers_both_notations_and_rejects_nonsense():
    assert sources.cell_range("R5C1:R5C4") == engine_pb2.CellRange(
        first_row=5, first_column=1, last_row=5, last_column=4
    )
    assert sources.cell_range("C7") == engine_pb2.CellRange(
        first_row=7, first_column=3, last_row=7, last_column=3
    )
    assert sources.cell_range("$A$1:$B$2").last_column == 2
    assert sources.cell_range("'Sheet 1'!AA10:AB11").first_column == 27
    assert sources.cell_range("R5C4:R5C1") is None
    assert sources.cell_range("R0C1:R1C1") is None
    assert sources.cell_range("not a range") is None
    assert sources.cell_range(None) is None


def test_a_callers_traceparent_puts_the_retrieval_in_its_trace(engine):
    """#23 step 2: the engine's span joins the trace the platform layer sent."""
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from kb_agent.observability import tracing

    _, stub, _ = engine
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracing._provider = provider
    try:
        trace_id, parent_id = "4bf92f3577b34da6a3ce929d0e0e4736", "00f067aa0ba902b7"
        metadata = [*auth(), ("traceparent", f"00-{trace_id}-{parent_id}-01")]
        assert stub.Retrieve(retrieve_request(), metadata=metadata, timeout=30).request_id
        assert stub.Retrieve(retrieve_request(), metadata=auth(), timeout=30).request_id
    finally:
        tracing._provider = None
    joined, alone = [s for s in exporter.get_finished_spans() if s.name == "grpc.retrieve"]
    assert format(joined.context.trace_id, "032x") == trace_id
    assert joined.parent is not None and format(joined.parent.span_id, "016x") == parent_id
    assert alone.parent is None and format(alone.context.trace_id, "032x") != trace_id


def test_callers_see_only_the_codes_server_design_allows():
    """#76: each engine code goes out under a DESIGN 6.1 name, its gRPC status unchanged."""
    from kb_agent.grpc_service.errors import CODES, WIRE, EngineFailure, rpc_failure, wire_code

    allowed = {
        "AUTH_REQUIRED",
        "NOT_FOUND",
        "INVALID_ARGUMENT",
        "QUESTION_OUT_OF_SCOPE",
        "REQUEST_ID_CONFLICT",
        "ENGINE_BUSY",
        "ENGINE_UNAVAILABLE",
        "ENGINE_RESOURCE_EXHAUSTED",
        "DEADLINE_EXCEEDED",
        "REQUEST_CANCELED",
        "INTERNAL_ERROR",
        "ANSWER_INVALID_RESULT",
        "RUN_SOURCE_REMOVED",
        "RUN_ACCESS_BLOCKED",
        "NOT_IMPLEMENTED",
        "IMPORT_ROOT_NOT_CONFIGURED",
        "IMPORT_NOT_RESUMABLE",
        "DOCUMENT_VERSION_CONFLICT",
        "DOCUMENT_VERSION_DELETED",
    }
    assert set(WIRE) <= set(CODES)
    assert {wire_code(code) for code in CODES} == allowed
    for code in CODES:
        status = rpc_failure(EngineFailure(code, "r-1"))
        assert (status.code, status.details) == (CODES[code], wire_code(code))
