"""In-process Answer (fixed) and GetRun over a synthetic library; no real model calls."""

import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import grpc
import pytest
from grpc_health.v1 import health_pb2, health_pb2_grpc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_grpc_service import KB, TOKEN, WS, auth, failure, retrieve_request
from test_library import until
from test_library_qa import checkpoint_reranker
from test_library_qa import library as library_fixture
from test_qa_api import FakeGateway

from kb_agent.config import LocalSettings
from kb_agent.grpc_service.agent import engine_agent
from kb_agent.grpc_service.answer import (
    claims_checked,
    evidence_found,
    run_key,
    with_history,
)
from kb_agent.grpc_service.server import EngineServer
from kb_agent.llm.gateway import GatewayError
from kb_agent.llm.usage import completion_metadata
from kb_agent.qa.library_access import LibraryAccess
from kb_agent.qa.pipeline import QAPipeline
from kb_agent.retrieval.library import LibraryRetriever
from kb_agent.retrieval.runtime import RetrievalRuntime
from kb_agent.storage.catalog import Catalog
from kb_agent.storage.qa_runs import RunStore
from knowtrace.engine.v1 import engine_pb2, engine_pb2_grpc

library = library_fixture
PB = engine_pb2
QUESTION = "库存编号?"


class ReportingGateway(FakeGateway):
    """Replies like a provider that names its model and reports exact usage."""

    def complete_with_metadata(self, payload):
        response, metadata = super().complete_with_metadata(payload)
        response["model"] = "provider-model-v4"
        response["usage"] = dict(prompt_tokens=42, completion_tokens=20, total_tokens=62)
        return response, completion_metadata(response, metadata)


class FailingGateway(FakeGateway):
    def complete_with_metadata(self, payload):
        raise GatewayError("LLM_CONNECTION_FAILED")


class BlockingGateway(FakeGateway):
    """Holds generation until cancelled or past its deadline, like a slow provider."""

    def __init__(self):
        super().__init__()
        self.entered = threading.Event()

    def complete_bounded(self, payload, *, observer=None, cancelled=None, deadline=None, **kw):
        self.entered.set()
        while not cancelled():
            if time.monotonic() >= deadline:
                raise GatewayError("LLM_TIMEOUT")
            time.sleep(0.01)
        raise GatewayError("LLM_CANCELLED")


class LostReplyGateway(FakeGateway):
    """The request went out and no definite end came back, as with a dropped connection."""

    def complete_bounded(self, payload, *, observer=None, **kwargs):
        observer(True)
        raise GatewayError("LLM_CONNECTION_FAILED")


@pytest.fixture
def make_engine(library, monkeypatch):
    settings, embedding, indexes, repository = library
    monkeypatch.setenv("KNOWTRACE_ENGINE_TOKEN", TOKEN)
    opened = []

    def make(gateway=None, *, agent=False, reranker=None, **overrides):
        """``agent`` serves the agent strategy; ``reranker`` is a stand-in reranker factory."""
        scoped = LocalSettings(
            data_dir=settings.data_dir,
            rerank_enabled=reranker is not None,
            grpc_workspace_id=WS,
            grpc_knowledge_base_id=KB,
            **overrides,
        )
        worker = RetrievalRuntime(
            scoped,
            corpus="library",
            factory=lambda s: LibraryRetriever(
                s,
                embedder=embedding,
                indexes=indexes,
                reranker_factory=reranker or (lambda _: pytest.fail("reranker loaded")),
            ),
        )
        worker.start()
        gateway = gateway if gateway is not None else FakeGateway()
        store = RunStore(scoped.data_dir / "app-runs")
        pipeline = QAPipeline(
            worker,
            gateway,
            store,
            scoped,
            corpus="library",
            library_access=LibraryAccess(scoped),
            agent=engine_agent(scoped, gateway) if agent else None,
        )
        server = EngineServer(scoped, worker, pipeline=pipeline, port=0)
        port = server.start()
        server.set_ready(True)
        channel = grpc.insecure_channel(f"127.0.0.1:{port}")
        opened.append((channel, server, worker))
        return SimpleNamespace(
            stub=engine_pb2_grpc.EngineServiceStub(channel),
            health=health_pb2_grpc.HealthStub(channel),
            gateway=gateway,
            pipeline=pipeline,
            store=store,
            settings=scoped,
            repository=repository,
            worker=worker,
        )

    yield make
    for channel, server, worker in opened:
        channel.close()
        server.stop(0)
        worker.close()


def answer_request(**overrides):
    values = dict(request_id="ans-1", workspace_id=WS, knowledge_base_ids=[KB], question=QUESTION)
    return PB.AnswerRequest(**(values | overrides))


def read_request(target="ans-1", **overrides):
    values = dict(request_id="read-1", workspace_id=WS, target_request_id=target)
    return PB.GetRunRequest(**(values | overrides))


def events(stub, request, **kwargs):
    return list(stub.Answer(request, metadata=auth(), timeout=30, **kwargs))


def assert_still_serving(engine):
    """After a stop inside reranking the library is ready by itself and answers again."""
    assert engine.worker.ready and engine.worker.library_status["state"] == "ready"
    assert engine.stub.Retrieve(retrieve_request(), metadata=auth(), timeout=30).chunks
    done = events(engine.stub, answer_request(request_id="ans-next"))[-1].done
    assert done.result.status == PB.ANSWER_STATUS_SUPPORTED


def test_answer_streams_stages_then_citations_then_exactly_one_done(make_engine):
    engine = make_engine()
    stream = events(engine.stub, answer_request())
    kinds = [event.WhichOneof("event") for event in stream]
    assert [e.stage.name for e in stream if e.HasField("stage")] == [
        "retrieval",
        "generation",
        "citation",
    ]
    assert kinds.count("done") == 1 and kinds[-1] == "done" and "delta" not in kinds
    done = stream[-1].done
    result = done.result
    assert done.request_id == "ans-1" and done.finish_reason == PB.FINISH_REASON_STOP
    assert result.status == PB.ANSWER_STATUS_SUPPORTED
    assert result.actual_strategy == PB.STRATEGY_FAST and result.fallback_reason_code == ""
    assert [c.text for c in result.claims] == ["先审核，再交财务。"]
    assert result.claims[0].kind == PB.CLAIM_KIND_FACT
    # Citations streamed before Done are the complete final set, unique by evidence ID.
    streamed = [e.citation for e in stream if e.HasField("citation")]
    assert streamed == list(result.citations)
    cited = {i for claim in result.claims for i in claim.evidence_ids}
    assert {c.evidence_id for c in result.citations} == cited
    (usage,) = done.model_usage
    assert (usage.stage, usage.provider, usage.model) == (
        "generation",
        "openai_compatible",
        engine.settings.model_alias,
    )
    # The fake gateway reports no validated usage: UNSPECIFIED, counts absent, no total.
    assert usage.source == PB.USAGE_SOURCE_UNSPECIFIED
    assert not usage.HasField("input_tokens") and not done.HasField("usage")
    run = engine.store.load(run_key(WS, "ans-1"))
    catalog = {entry["id"]: entry for entry in run["sent_catalog"]}
    for citation in result.citations:
        entry = catalog[citation.evidence_id]
        assert citation.quote == entry["text"] and citation.snippet == ""
        assert citation.model_call_id == usage.call_id
        assert citation.sent_evidence_id == citation.evidence_id
        assert citation.chunk_id == run["evidence_refs"][citation.evidence_id]["chunk_id"]
        anchor = citation.anchor
        assert anchor.scope in (PB.EVIDENCE_SCOPE_RECORD, PB.EVIDENCE_SCOPE_CHUNK)
        assert anchor.parent_evidence_id == entry["parent_evidence_id"]
        assert anchor.parent_text_sha256 == entry["parent_text_sha256"]
        assert (anchor.start, anchor.end) == (entry["start"], entry["end"])
        assert citation.source.document_id and len(citation.source.text_sha256) == 64
        assert not citation.review_required
    assert run["engine_request"]["request_id"] == "ans-1" and run["state"] == "completed"


def test_provider_usage_and_model_name_reach_done(make_engine):
    engine = make_engine(ReportingGateway())
    done = events(engine.stub, answer_request())[-1].done
    (usage,) = done.model_usage
    assert usage.model == "provider-model-v4"
    assert usage.source == PB.USAGE_SOURCE_PROVIDER_REPORTED
    assert (usage.input_tokens, usage.output_tokens) == (42, 20)
    assert (done.usage.input_tokens, done.usage.output_tokens) == (42, 20)


def test_support_check_runs_only_when_the_request_asks(make_engine):
    engine = make_engine()
    plain = events(engine.stub, answer_request())[-1].done
    checked = events(engine.stub, answer_request(request_id="ans-2", support_check=True))[-1].done
    assert [u.stage for u in plain.model_usage] == ["generation"]
    assert [u.stage for u in checked.model_usage] == ["generation", "support_check"]
    assert len({u.call_id for u in checked.model_usage}) == 2
    assert engine.gateway.support_calls


def test_insufficient_answer_ends_with_done_and_no_citations(make_engine):
    engine = make_engine()
    engine.gateway.mode = "insufficient"
    stream = events(engine.stub, answer_request())
    assert not any(e.HasField("citation") for e in stream)
    result = stream[-1].done.result
    assert result.status == PB.ANSWER_STATUS_INSUFFICIENT
    assert list(result.missing_info) == ["资料未提供住宿金额。"] and not result.claims


def test_reused_request_id_is_refused_and_ids_differing_in_case_are_distinct(make_engine):
    engine = make_engine()
    events(engine.stub, answer_request())
    code, detail = failure(lambda: events(engine.stub, answer_request()))
    assert (code, detail.code, detail.request_id) == (
        grpc.StatusCode.ALREADY_EXISTS,
        "REQUEST_ID_CONFLICT",
        "ans-1",
    )
    assert len(engine.gateway.calls) == 1
    assert events(engine.stub, answer_request(request_id="ANS-1"))[-1].done.request_id == "ANS-1"
    assert run_key(WS, "ans-1") != run_key(WS, "ANS-1")


@pytest.mark.parametrize(
    ("changes", "status", "code"),
    [
        (dict(question="  "), grpc.StatusCode.INVALID_ARGUMENT, "INVALID_ARGUMENT"),
        (dict(question="问" * 1001), grpc.StatusCode.INVALID_ARGUMENT, "INVALID_ARGUMENT"),
        (dict(strategy=7), grpc.StatusCode.INVALID_ARGUMENT, "INVALID_ARGUMENT"),
        (
            dict(history=[PB.Turn(role=PB.ROLE_UNSPECIFIED, content="早先的问题")]),
            grpc.StatusCode.INVALID_ARGUMENT,
            "INVALID_ARGUMENT",
        ),
        (
            dict(history=[PB.Turn(role=PB.ROLE_USER, content="早先", request_id="ans-0")]),
            grpc.StatusCode.INVALID_ARGUMENT,
            "INVALID_ARGUMENT",
        ),
        (
            dict(agent_limits=PB.AgentLimits(max_steps=9)),
            grpc.StatusCode.INVALID_ARGUMENT,
            "INVALID_ARGUMENT",
        ),
        (
            dict(agent_limits=PB.AgentLimits(max_tokens=0)),
            grpc.StatusCode.INVALID_ARGUMENT,
            "INVALID_ARGUMENT",
        ),
        # This engine is built without the gRPC agent (make_engine(agent=False)).
        (dict(strategy=PB.STRATEGY_AGENT), grpc.StatusCode.UNIMPLEMENTED, "NOT_IMPLEMENTED"),
        (
            dict(history=[PB.Turn(role=PB.ROLE_USER, content=" ")]),
            grpc.StatusCode.INVALID_ARGUMENT,
            "INVALID_ARGUMENT",
        ),
        (dict(knowledge_base_ids=[]), grpc.StatusCode.NOT_FOUND, "NOT_FOUND"),
    ],
)
def test_argument_checks_refuse_before_any_work(make_engine, changes, status, code):
    engine = make_engine()
    observed, detail = failure(lambda: events(engine.stub, answer_request(**changes)))
    assert (observed, detail.code, detail.request_id) == (status, code, "ans-1")
    assert engine.gateway.calls == [] and not engine.store.exists(run_key(WS, "ans-1"))


def test_a_follow_up_carries_the_earlier_question_and_getrun_echoes_what_was_asked(make_engine):
    engine = make_engine()
    history = [
        PB.Turn(role=PB.ROLE_USER, content="库存 AX-17 的数量是多少？"),
        PB.Turn(role=PB.ROLE_ASSISTANT, content="复述的回答不算数"),
    ]
    request = answer_request(question="那它的编号呢？", history=history)
    assert [e.WhichOneof("event") for e in events(engine.stub, request)][-1] == "done"
    run = engine.store.load(run_key(WS, "ans-1"))
    assert "那它的编号呢？" in run["question"]
    assert "库存 AX-17 的数量是多少？" in run["question"]
    assert "复述" not in run["question"]
    record = engine.stub.GetRun(
        PB.GetRunRequest(request_id="get-1", workspace_id=WS, target_request_id="ans-1"),
        metadata=auth(),
    ).run
    assert record.request.question == "那它的编号呢？"


def test_history_leaves_a_complete_question_alone():
    request = answer_request(
        question="AX-17 的数量是多少？", history=[PB.Turn(role=PB.ROLE_USER, content="别的问题")]
    )
    assert with_history(request, request.question) == request.question
    assert with_history(answer_request(), "问题") == "问题"


def test_agent_limits_over_the_duration_cap_are_rejected(make_engine):
    engine = make_engine()
    limits = PB.AgentLimits()
    limits.max_duration.FromSeconds(121)
    code, detail = failure(lambda: events(engine.stub, answer_request(agent_limits=limits)))
    assert (code, detail.code) == (grpc.StatusCode.INVALID_ARGUMENT, "INVALID_ARGUMENT")


def test_model_failure_uses_a_fixed_code_and_is_readable_afterwards(make_engine):
    engine = make_engine(FailingGateway())
    code, detail = failure(lambda: events(engine.stub, answer_request()))
    assert (code, detail.code, detail.request_id) == (
        grpc.StatusCode.UNAVAILABLE,
        "ENGINE_UNAVAILABLE",
        "ans-1",
    )
    record = engine.stub.GetRun(read_request(), metadata=auth()).run
    assert record.state == PB.RUN_STATE_FAILED and not record.HasField("result")
    assert record.error.code == "ENGINE_UNAVAILABLE" and record.error.request_id == "ans-1"
    assert record.trace[-1].error.code == "ENGINE_UNAVAILABLE"
    assert record.HasField("finished_at")


def test_get_run_returns_the_frozen_record(make_engine):
    engine = make_engine(ReportingGateway())
    metadata = auth() + [("x-trace-id", "trace-01")]
    stream = list(engine.stub.Answer(answer_request(), metadata=metadata, timeout=30))
    done = stream[-1].done
    record = engine.stub.GetRun(read_request(), metadata=auth()).run
    assert (record.request_id, record.workspace_id) == ("ans-1", WS)
    assert record.state == PB.RUN_STATE_SUCCEEDED and record.result == done.result
    assert record.request.question == QUESTION and list(record.request.knowledge_base_ids) == [KB]
    assert not record.request.support_check and not record.HasField("error")
    run = engine.store.load(run_key(WS, "ans-1"))
    assert run["engine_request"]["trace_id"] == "trace-01"
    (call,) = record.model_calls
    assert call.call_id == done.model_usage[0].call_id and call.usage == done.model_usage[0]
    # Every segment actually sent, cited or not, with its own source and anchor.
    assert call.evidence_captured
    assert [e.evidence_id for e in call.sent_evidence] == [e["id"] for e in run["sent_catalog"]]
    assert all(e.source.document_id and e.anchor.parent_text_sha256 for e in call.sent_evidence)
    assert not call.HasField("raw_response")  # The fake gateway is not a transport.
    names = [stage.name for stage in record.trace]
    assert "retrieval" in names and "generation" in names
    assert next(s for s in record.trace if s.name == "generation").call_id == call.call_id
    assert record.finished_at.ToDatetime() >= record.started_at.ToDatetime()


def test_get_run_scope_and_identity_checks(make_engine):
    engine = make_engine()
    events(engine.stub, answer_request())
    code, detail = failure(lambda: engine.stub.GetRun(read_request("ans-9"), metadata=auth()))
    assert (code, detail.code, detail.request_id) == (
        grpc.StatusCode.NOT_FOUND,
        "NOT_FOUND",
        "read-1",
    )
    code, detail = failure(
        lambda: engine.stub.GetRun(read_request(workspace_id="other"), metadata=auth())
    )
    assert (code, detail.code) == (grpc.StatusCode.NOT_FOUND, "NOT_FOUND")
    code, detail = failure(lambda: engine.stub.GetRun(read_request("bad id"), metadata=auth()))
    assert (code, detail.code, detail.request_id) == (
        grpc.StatusCode.INVALID_ARGUMENT,
        "INVALID_ARGUMENT",
        "read-1",
    )
    # A record under the right key but bound to another request is not this run.
    run = engine.store.load(run_key(WS, "ans-1"))
    run["engine_request"]["request_id"] = "ans-x"
    engine.store.save(run)
    code, detail = failure(lambda: engine.stub.GetRun(read_request(), metadata=auth()))
    assert (code, detail.code) == (grpc.StatusCode.NOT_FOUND, "NOT_FOUND")


def test_changed_sources_need_review_and_deleted_sources_block_the_record(make_engine):
    engine = make_engine()
    events(engine.stub, answer_request())
    doc_id = engine.repository.records()[0]["doc_id"]
    with Catalog(engine.settings.data_dir) as catalog:
        catalog.rename_document(doc_id, "new-name.txt")
    record = engine.stub.GetRun(read_request(), metadata=auth()).run
    assert record.result.citations and all(c.review_required for c in record.result.citations)
    # The frozen quote and anchor are unchanged; only the read-time flag differs.
    run = engine.store.load(run_key(WS, "ans-1"))
    assert record.result.citations[0].quote == run["sent_catalog"][0]["text"]
    with Catalog(engine.settings.data_dir) as catalog:
        catalog._connection.execute("UPDATE documents SET deleted=1 WHERE doc_id=?", (doc_id,))
    code, detail = failure(lambda: engine.stub.GetRun(read_request(), metadata=auth()))
    assert (code, detail.code, detail.request_id) == (
        grpc.StatusCode.FAILED_PRECONDITION,
        "RUN_SOURCE_REMOVED",
        "read-1",
    )


def test_cancel_stops_the_run_while_get_run_and_busy_stay_answerable(make_engine):
    engine = make_engine(BlockingGateway())
    call = engine.stub.Answer(answer_request(), metadata=auth(), timeout=30)
    received = []
    reader = threading.Thread(target=lambda: received.extend(_drain(call)), daemon=True)
    reader.start()
    assert engine.gateway.entered.wait(10)
    running = engine.stub.GetRun(read_request(), metadata=auth(), timeout=10).run
    assert running.state == PB.RUN_STATE_RUNNING and not running.HasField("result")
    code, detail = failure(lambda: events(engine.stub, answer_request(request_id="ans-2")))
    assert (code, detail.code) == (grpc.StatusCode.RESOURCE_EXHAUSTED, "ENGINE_BUSY")
    call.cancel()
    reader.join(10)
    until(lambda: not engine.pipeline.busy)
    record = engine.stub.GetRun(read_request(), metadata=auth()).run
    assert record.state == PB.RUN_STATE_CANCELED and record.error.code == "REQUEST_CANCELED"
    assert [e.stage.name for e in received] == ["retrieval", "generation"]


def test_caller_deadline_ends_the_run_as_a_timeout(make_engine):
    engine = make_engine(BlockingGateway())
    with pytest.raises(grpc.RpcError) as info:
        list(engine.stub.Answer(answer_request(), metadata=auth(), timeout=1.5))
    assert info.value.code() == grpc.StatusCode.DEADLINE_EXCEEDED
    until(lambda: not engine.pipeline.busy)
    record = engine.stub.GetRun(read_request(), metadata=auth()).run
    assert record.state == PB.RUN_STATE_TIMED_OUT and record.error.code == "DEADLINE_EXCEEDED"
    assert not engine.pipeline.recovery_required


def _drain(call):
    try:
        yield from call
    except grpc.RpcError:
        return


def test_a_lost_model_reply_fails_only_that_run(make_engine):
    """#22 0f: the model service is external, so the engine keeps serving."""
    engine = make_engine(LostReplyGateway())
    code, detail = failure(lambda: events(engine.stub, answer_request()))
    assert (code, detail.code) == (grpc.StatusCode.UNAVAILABLE, "ENGINE_UNAVAILABLE")
    assert not engine.pipeline.recovery_required
    status = engine.health.Check(health_pb2.HealthCheckRequest(service="")).status
    assert status == health_pb2.HealthCheckResponse.SERVING


def test_a_run_that_leaves_local_cleanup_uncertain_turns_health_off(make_engine):
    holder = {}

    class CleanupFails(FakeGateway):
        def complete_bounded(self, payload, *, observer=None, **kwargs):
            holder["engine"].pipeline.cleanup_uncertain = True
            raise GatewayError("LLM_CONNECTION_FAILED")

    engine = holder["engine"] = make_engine(CleanupFails())
    failure(lambda: events(engine.stub, answer_request()))
    assert engine.pipeline.recovery_required
    status = engine.health.Check(health_pb2.HealthCheckRequest(service="")).status
    assert status == health_pb2.HealthCheckResponse.NOT_SERVING
    code, detail = failure(lambda: events(engine.stub, answer_request(request_id="ans-2")))
    assert (code, detail.code) == (grpc.StatusCode.UNAVAILABLE, "ENGINE_UNAVAILABLE")


@pytest.mark.parametrize("ending", ["answer cancel", "retrieve deadline"])
def test_a_stop_inside_reranking_keeps_the_engine_serving(make_engine, ending):
    """#22: a cancel or deadline between rerank batches no longer leaves ENGINE_NOT_READY."""
    entered, stopped = threading.Event(), []
    engine = make_engine(reranker=checkpoint_reranker(entered, stopped))
    if ending == "answer cancel":
        call = engine.stub.Answer(answer_request(), metadata=auth(), timeout=30)
        reader = threading.Thread(target=lambda: list(_drain(call)), daemon=True)
        reader.start()
        assert entered.wait(10)
        call.cancel()
        reader.join(10)
        until(lambda: not engine.pipeline.busy)
        record = engine.stub.GetRun(read_request(), metadata=auth()).run
        assert record.state == PB.RUN_STATE_CANCELED and record.error.code == "REQUEST_CANCELED"
        assert stopped == ["RETRIEVAL_CANCELLED"]
    else:
        with pytest.raises(grpc.RpcError) as info:
            engine.stub.Retrieve(retrieve_request(), metadata=auth(), timeout=1)
        assert info.value.code() == grpc.StatusCode.DEADLINE_EXCEEDED
        until(lambda: stopped and not engine.worker.active)
        # At the RPC deadline the server sees the end as its cancel or its deadline.
        assert stopped[0] in {"RETRIEVAL_CANCELLED", "RETRIEVAL_TIMEOUT"}
    assert not engine.gateway.calls
    assert_still_serving(engine)


def test_a_library_left_unavailable_is_reopened_by_the_next_request(make_engine):
    engine = make_engine()
    engine.worker._backend._failed(RuntimeError("synthetic read failure"))
    assert not engine.worker.ready  # As a failed read or a version change leaves it.
    assert engine.stub.Retrieve(retrieve_request(), metadata=auth(), timeout=30).chunks
    assert engine.worker.ready
    assert events(engine.stub, answer_request())[-1].done.result.claims


def test_a_refresh_that_cannot_help_runs_once_per_request(make_engine, monkeypatch):
    engine = make_engine()
    engine.worker._backend._failed(RuntimeError("synthetic read failure"))
    refreshes = []
    monkeypatch.setattr(engine.worker, "refresh", lambda: refreshes.append(True))
    code, detail = failure(lambda: engine.stub.Retrieve(retrieve_request(), metadata=auth()))
    assert (code, detail.code, len(refreshes)) == (
        grpc.StatusCode.UNAVAILABLE,
        "ENGINE_UNAVAILABLE",
        1,
    )
    code, detail = failure(lambda: events(engine.stub, answer_request()))
    assert (detail.code, len(refreshes)) == ("ENGINE_UNAVAILABLE", 2)


def test_an_out_of_scope_question_has_its_own_code_and_calls_no_model(make_engine):
    """#76: asking for advice is a refusal the caller can tell from a malformed question."""
    engine = make_engine()
    question = answer_request(question="现在买入还是卖出比亚迪？")
    code, detail = failure(lambda: events(engine.stub, question))
    assert (code, detail.code) == (grpc.StatusCode.INVALID_ARGUMENT, "QUESTION_OUT_OF_SCOPE")
    assert not engine.gateway.calls


def test_checked_events_stay_off_unless_configured(make_engine):
    kinds = {e.WhichOneof("event") for e in events(make_engine().stub, answer_request())}
    assert not kinds & {"evidence_found", "claim_checked"}


def test_checked_events_frame_the_answer_in_the_contract_order(make_engine):
    """#96: one preview between retrieval and generation; claims after citations, then Done."""
    engine = make_engine(grpc_checked_events=True)
    stream = events(engine.stub, answer_request())
    kinds = [e.WhichOneof("event") for e in stream]
    names = [
        e.stage.name if kind == "stage" else kind for e, kind in zip(stream, kinds, strict=True)
    ]
    assert names[:3] == ["retrieval", "evidence_found", "generation"]
    assert kinds.count("evidence_found") == 1 and kinds[-1] == "done"
    result = stream[-1].done.result
    after_citations = max(i for i, kind in enumerate(kinds) if kind == "citation") + 1
    assert kinds[after_citations:-1] == ["claim_checked"] * len(result.claims) != []
    claims = [e.claim_checked for e in stream if e.HasField("claim_checked")]
    assert [(c.index, c.text, list(c.evidence_ids)) for c in claims] == [
        (i, c.text, list(c.evidence_ids)) for i, c in enumerate(result.claims)
    ]
    places = stream[1].evidence_found.items
    run = engine.store.load(run_key(WS, "ans-1"))
    parents = list(dict.fromkeys(e["parent_evidence_id"] for e in run["sent_catalog"]))
    assert [p.evidence_id for p in places] == parents[:32]
    assert {i.split(".")[0] for c in claims for i in c.evidence_ids} <= set(parents)
    for place in places:
        assert place.source and not {"/", "\\"} & set(place.source)
        assert not place.HasField("page") or place.page >= 1


def test_a_preview_carries_places_only_within_the_contract_limits():
    items = [
        dict(evidence_id="E1", source="年报/2025/年报.pdf", location="第 3 页", page=3),
        dict(evidence_id="E1", source="重复.pdf", location="", page=1),
        dict(evidence_id="E2.S1", source="a.pdf", location="", page=1),
        dict(evidence_id="E3", source="https://example.com/a.pdf", location="网页", page=0),
        dict(evidence_id="E4", source="C:\\资料\\b.docx", location="正文表格 2", page=None),
    ]
    places = evidence_found(items).items
    assert [(p.evidence_id, p.source, p.page if p.HasField("page") else None) for p in places] == [
        ("E1", "年报.pdf", 3),
        ("E3", "", None),
        ("E4", "b.docx", None),
    ]
    many = [dict(evidence_id=f"E{i}", source="a.pdf", location="", page=1) for i in range(1, 41)]
    assert [p.evidence_id for p in evidence_found(many).items] == [f"E{i}" for i in range(1, 33)]


def test_claims_go_out_all_together_or_not_at_all():
    """#96: ClaimChecked repeats Done's claims exactly; one unsendable claim stops them all."""

    def result(*claims):
        message = PB.AnswerResult(
            citations=[PB.Citation(evidence_id="E1.S1"), PB.Citation(evidence_id="E2.S1")]
        )
        for text, ids in claims:
            message.claims.add(text=text, kind=PB.CLAIM_KIND_FACT, evidence_ids=ids)
        return message

    sent = claims_checked(result(("甲", ["E1.S1"]), ("乙", ["E2.S1", "E1.S1"])))
    assert [(c.index, c.text, list(c.evidence_ids)) for c in sent] == [
        (0, "甲", ["E1.S1"]),
        (1, "乙", ["E2.S1", "E1.S1"]),
    ]
    assert claims_checked(result(("甲", ["E1.S1"]), ("推断", []))) == []
    assert claims_checked(result(("甲", ["E3.S1"]))) == []
    assert claims_checked(result(("甲", ["E1.S1", "E1.S1"]))) == []
    assert claims_checked(result(("  ", ["E1.S1"]))) == []
    assert claims_checked(result(*[("甲", ["E1.S1"])] * 129)) == []
    assert claims_checked(result()) == []
