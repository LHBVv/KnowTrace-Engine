"""Synthetic end-to-end QA and retained source-provenance boundaries."""

import hashlib
import json
import sys
import threading
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agent_plain import PLAIN_AGENT
from test_agent_loop import (
    SEARCH,
    FinishingPlanner,
    ScriptPlanner,
    action,
    finish_previous,
    read_first,
    read_previous,
)
from test_agent_tools import engine as engine_fixture
from test_library import until
from test_library_qa import library as library_fixture
from test_library_qa import publish_next
from test_persistent_index import FakeFactory, SyntheticEmbedding, make_snapshot
from test_qa_api import FakeGateway
from test_zip_import import context as zip_fixture
from test_zip_import import enqueue

from kb_agent.agents.loop import AgentError, AgentLimits, PlannerLoop
from kb_agent.agents.tools import ToolError
from kb_agent.api.app import create_app
from kb_agent.config import LocalSettings
from kb_agent.qa.library_access import LibraryAccess
from kb_agent.qa.pipeline import freeze_retrieval
from kb_agent.retrieval.interfaces import RetrievalError
from kb_agent.retrieval.library import LibraryQueryError, LibraryRetriever
from kb_agent.retrieval.persistent import IndexStore
from kb_agent.retrieval.runtime import RetrievalFailure, RetrievalRuntime
from kb_agent.storage.catalog import Catalog

engine, library = engine_fixture, library_fixture
zip_context = zip_fixture


@pytest.fixture
def pipe(tmp_path, monkeypatch):
    settings = LocalSettings(data_dir=tmp_path, rerank_enabled=False, **PLAIN_AGENT)
    embedding = SyntheticEmbedding()
    indexes = IndexStore(tmp_path, client_factory=FakeFactory())
    repository = make_snapshot(tmp_path, embedding)
    indexes.build(repository, embedding).close()
    monkeypatch.setattr("kb_agent.qa.pipeline.model_fingerprint", lambda *a: embedding.fingerprint)

    def start(mode="normal"):
        retriever = LibraryRetriever(settings, embedder=embedding, indexes=indexes)
        if mode == "long-query":

            def too_long(_):
                raise RetrievalError("QUESTION_TOO_LONG")

            embedding.encode_query = too_long
        elif mode == "slow-query":
            entered, release = threading.Event(), threading.Event()
            original = embedding.encode_query

            def delayed(query):
                entered.set()
                assert release.wait(10)
                return original(query)

            embedding.encode_query = delayed
        runtime = RetrievalRuntime(
            settings, corpus="library", factory=lambda _: retriever, timeout_seconds=8
        )
        if mode == "slow-query":
            runtime.entered, runtime.release = entered, release
        return runtime

    return settings, start


def test_runtime_agent_answer_and_historical_citation_without_planner_paths(pipe):
    settings, start = pipe
    worker, gateway = start(), FakeGateway()
    planner = ScriptPlanner([SEARCH, read_previous, finish_previous] * 2)
    with TestClient(
        create_app(
            settings, worker=worker, gateway=gateway, corpus="library", agent=PlannerLoop(planner)
        ),
        base_url="http://127.0.0.1:8765",
    ) as client:
        until(lambda: client.get("/ready").status_code == 200)
        backend = worker._backend
        identifiers = []
        for _ in range(2):
            response = client.post("/qa", json={"question": "库存 AX-17 规则"})
            assert response.status_code == 200, response.text
            answer = response.json()
            identifiers.append(answer["request_id"])
            evidence_id = answer["claims"][0]["evidence_ids"][0]
            assert evidence_id == "E1.S1"
            citation = client.get(f"/runs/{answer['request_id']}/citations/{evidence_id}")
            assert citation.status_code == 200, citation.text
            assert "AX-17" in citation.json()["supporting_quote"]
            trace = client.get(f"/runs/{answer['request_id']}/trace").json()
            assert trace["agent"] == dict(protocol="readonly-agent-v1", mode="agent")
            assert trace["agent_retrieval"]["selected_count"] == 1
            assert len([r for r in trace["trace"] if r["stage"] == "agent_plan"]) == 3
            assert worker._backend is backend and not worker.active
            for view in (answer, citation.json(), trace):
                rendered = json.dumps(view, ensure_ascii=False).replace("\\\\", "\\")
                assert str(settings.data_dir) not in rendered
            assert "source_path" not in json.dumps([c["observations"] for c in planner.calls])
        assert len(gateway.calls) == 2 and identifiers[0] != identifiers[1]
        with Catalog(settings.data_dir) as catalog:
            doc_id = catalog.snapshot().records()[0]["doc_id"]
            catalog._connection.execute("UPDATE documents SET deleted=1 WHERE doc_id=?", (doc_id,))
            catalog._connection.commit()
        blocked = client.get(f"/runs/{identifiers[0]}/citations/E1.S1")
        assert blocked.status_code == 503
        assert blocked.json()["error_code"] == "LIBRARY_ACCESS_BLOCKED"
    assert worker._backend is None


def test_same_request_fixed_fallback_generates_once_and_reuses_index(pipe):
    settings, start = pipe
    worker, gateway = start(), FakeGateway()
    planner = ScriptPlanner([SEARCH])
    with TestClient(
        create_app(
            settings,
            worker=worker,
            gateway=gateway,
            corpus="library",
            agent=PlannerLoop(planner, limits=AgentLimits(max_steps=1)),
        ),
        base_url="http://127.0.0.1:8765",
    ) as client:
        until(lambda: client.get("/ready").status_code == 200)
        backend = worker._backend
        response = client.post("/qa", json={"question": "库存规则"})
        assert response.status_code == 200, response.text
        trace = client.get(f"/runs/{response.json()['request_id']}/trace").json()
        assert trace["agent"]["mode"] == "fallback" and "agent_retrieval" not in trace
        assert len([r for r in trace["trace"] if r["stage"] == "agent_fallback"]) == 1
        assert len(gateway.calls) == 1 and worker._backend is backend
        assert not worker.active and worker.ready


@pytest.mark.parametrize("sufficient", [False, True])
def test_finish_phase_keeps_canonical_selection_or_single_fallback_in_same_request(
    pipe, sufficient
):
    settings, start = pipe
    worker, gateway = start(), FakeGateway()
    planner = FinishingPlanner(
        [
            SEARCH,
            read_previous,
            finish_previous
            if sufficient
            else action("finish", status="insufficient", context_ids=[]),
        ]
    )
    with TestClient(
        create_app(
            settings,
            worker=worker,
            gateway=gateway,
            corpus="library",
            agent=PlannerLoop(planner, limits=AgentLimits(max_steps=3)),
        ),
        base_url="http://127.0.0.1:8765",
    ) as client:
        until(lambda: client.get("/ready").status_code == 200)
        backend = worker._backend
        response = client.post("/qa", json={"question": "库存规则"})
        assert response.status_code == 200, response.text
        identifier = response.json()["request_id"]
        trace = client.get(f"/runs/{identifier}/trace").json()
        assert trace["agent"]["mode"] == ("agent" if sufficient else "fallback")
        assert len([t for t in trace["trace"] if t["stage"] == "agent_fallback"]) == (
            0 if sufficient else 1
        )
        finish = [t for t in trace["trace"] if t.get("phase") == "finish"]
        assert len(finish) == 1 and finish[0]["step"] == 3
        evidence_id = response.json()["claims"][0]["evidence_ids"][0]
        citation = client.get(f"/runs/{identifier}/citations/{evidence_id}")
        assert citation.status_code == 200 and citation.json()["supporting_quote"]
        assert len(gateway.calls) == 1 and worker._backend is backend
        assert not worker.active and worker.ready
        assert "source_path" not in json.dumps([c["observations"] for c in planner.calls])
        assert str(settings.data_dir) not in json.dumps(trace, ensure_ascii=False)
    assert worker._backend is None


@pytest.mark.parametrize("repeats,mode", [(1, "agent"), (2, "fallback")])
def test_repeat_feedback_preserves_tool_selection_or_one_fixed_fallback(pipe, repeats, mode):
    settings, start = pipe
    worker, gateway = start(), FakeGateway()
    planner = ScriptPlanner([SEARCH, read_first, *([read_first] * repeats), finish_previous])
    with TestClient(
        create_app(
            settings, worker=worker, gateway=gateway, corpus="library", agent=PlannerLoop(planner)
        ),
        base_url="http://127.0.0.1:8765",
    ) as client:
        until(lambda: client.get("/ready").status_code == 200)
        backend = worker._backend
        response = client.post("/qa", json={"question": "自编库存规则"})
        assert response.status_code == 200, response.text
        trace = client.get(f"/runs/{response.json()['request_id']}/trace").json()
        assert trace["agent"]["mode"] == mode
        assert len([r for r in trace["trace"] if r.get("repeated_read")]) == repeats
        if mode == "fallback":
            stops = [r for r in trace["trace"] if r["stage"] == "agent_stop"]
            assert stops[0]["error_code"] == "AGENT_NO_PROGRESS"
            assert len([r for r in trace["trace"] if r["stage"] == "agent_fallback"]) == 1
        else:
            assert trace["agent_retrieval"]["selected_count"] == 1
            chosen = planner.calls[-1]["observations"][-1]["result"]["data"]["context"]
            citation = response.json()["claims"][0]["citations"][0]
            assert citation["start"] >= chosen["start"] and citation["end"] <= chosen["end"]
            assert (
                citation["source"]["record_text_sha256"] == chosen["source"]["record_text_sha256"]
            )
        assert len(gateway.calls) == 1 and worker._backend is backend
        assert not worker.active and worker.ready
        assert str(settings.data_dir) not in json.dumps(trace, ensure_ascii=False)


def test_insufficient_agent_does_not_generate(pipe):
    settings, start = pipe
    gateway = FakeGateway()
    planner = ScriptPlanner([action("finish", status="insufficient", context_ids=[])])
    with TestClient(
        create_app(
            settings, worker=start(), gateway=gateway, corpus="library", agent=PlannerLoop(planner)
        ),
        base_url="http://127.0.0.1:8765",
    ) as client:
        until(lambda: client.get("/ready").status_code == 200)
        response = client.post("/qa", json={"question": "资料未给出的规则"})
        assert response.status_code == 200, response.text
        assert response.json()["status"] == "insufficient"
        assert not gateway.calls


def test_source_gap_preserves_real_evidence_and_final_model_can_reject_answerability(pipe):
    settings, start = pipe
    gateway = FakeGateway()
    gateway.mode = "insufficient"

    def gap(observations):
        result = finish_previous(observations)
        result["arguments"]["decision"] = "source_gap"
        return result

    planner = FinishingPlanner([SEARCH, read_previous, gap])
    with TestClient(
        create_app(
            settings,
            worker=start(),
            gateway=gateway,
            corpus="library",
            agent=PlannerLoop(planner, limits=AgentLimits(max_steps=3)),
        ),
        base_url="http://127.0.0.1:8765",
    ) as client:
        until(lambda: client.get("/ready").status_code == 200)
        response = client.post("/qa", json={"question": "资料未提供的字段"})
        assert response.status_code == 200, response.text
        assert response.json()["status"] == "insufficient" and not response.json()["claims"]
        assert len(gateway.calls) == 1
        sent = json.loads(gateway.calls[0]["messages"][1]["content"])["evidence"]
        context = planner.calls[-1]["observations"][-1]["result"]["data"]["context"]
        assert sent and sent[0]["text"] == context["text"]
        assert "source_gap" not in json.dumps(gateway.calls[0])
        trace = client.get(f"/runs/{response.json()['request_id']}/trace").json()
        assert trace["agent"]["mode"] == "agent"
        assert trace["agent_retrieval"]["status"] == "sufficient"
        assert not any(t["stage"] == "agent_fallback" for t in trace["trace"])


def test_fallback_query_limit_keeps_original_error_and_worker(pipe):
    _, start = pipe
    worker = start("long-query")
    worker.start()
    try:
        session = worker.tool_session()
        with pytest.raises(AgentError, match="QUESTION_TOO_LONG"):
            PlannerLoop(ScriptPlanner(["invalid-json"])).run(
                "库存规则", session, fallback=session.fixed_retrieve
            )
        assert worker.ready and not worker.active
        next_session = worker.tool_session()
        next_session.close()
    finally:
        worker.close()


class Bridge(RetrievalRuntime):
    """Serve the existing synthetic retriever through its ordinary runtime."""

    def __init__(self, retriever):
        super().__init__(retriever.settings, corpus="library", factory=lambda _: retriever)
        self.start()


def sealed(engine, *, start=None, max_chars=2000):
    bridge = Bridge(engine)
    session = bridge.tool_session()
    found = session.execute(SEARCH)
    args = dict(ref_id=found["data"]["hits"][0]["ref_id"], max_chars=max_chars)
    if start is not None:
        args["start"] = start
    context = session.execute(action("read_context", **args))["data"]["context"]
    session.execute(action("finish", status="sufficient", context_ids=[context["context_id"]]))
    snapshot = session.selection()
    session.close()
    return snapshot, context


def test_nonzero_long_slice_preserves_full_hash_and_history(tmp_path):
    settings = LocalSettings(data_dir=tmp_path, rerank_enabled=False)
    embedding = SyntheticEmbedding()
    indexes = IndexStore(tmp_path, client_factory=FakeFactory())
    text = "自编背景。" * 240 + "库存 AX-17。" * 240
    repository = make_snapshot(tmp_path, embedding, [text])
    indexes.build(repository, embedding).close()
    with LibraryRetriever(settings, embedder=embedding, indexes=indexes) as retriever:
        snapshot, context = sealed(retriever, start=1200, max_chars=2100)
    _, evidence = freeze_retrieval(snapshot)
    assert len(evidence) == 3
    assert context["start"] == 1200 and context["end"] == 3300
    for item in evidence.values():
        assert item.text == text[item.start : item.end] and item.start >= 1200
        assert item.parent_text_sha256 == hashlib.sha256(text.encode()).hexdigest()
    run = dict(corpus="library", sent_catalog=snapshot["catalog"])
    access = LibraryAccess(settings)
    access.historical(run)
    assert not access.needs_review(run)
    publish_next(settings, embedding)
    assert access.needs_review(run)
    access.historical(run)


@pytest.mark.parametrize(
    "start,max_chars,blank", [(0, 2000, False), (0, 3000, False), (1000, 600, True)]
)
def test_whitespace_segments_follow_existing_catalog_rules(tmp_path, start, max_chars, blank):
    settings = LocalSettings(data_dir=tmp_path, rerank_enabled=False)
    embedding = SyntheticEmbedding()
    indexes = IndexStore(tmp_path, client_factory=FakeFactory())
    text = "库存 AX-17" + " " * 2000 + "自编后段"
    repository = make_snapshot(tmp_path, embedding, [text])
    indexes.build(repository, embedding).close()
    with LibraryRetriever(settings, embedder=embedding, indexes=indexes) as retriever:
        if blank:
            with pytest.raises(ToolError, match="TOOL_INVALID"):
                sealed(retriever, start=start, max_chars=max_chars)
        else:
            snapshot, context = sealed(retriever, start=start, max_chars=max_chars)
            _, evidence = freeze_retrieval(snapshot)
            assert all(e.text == text[e.start : e.end] for e in evidence.values())
            assert len(evidence) == (1 if max_chars == 2000 else 2)
            if max_chars == 3000:
                assert list(evidence) == ["E1.S1", "E1.S3"]
            assert context["start"] == 0


def test_zip_selection_retains_canonical_provenance_and_historical_deletion(zip_context):
    path, settings, catalog, runner = zip_context
    payload = "Self-authored AX-17 inventory rules."
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("before.txt", payload)
    assert runner.run(enqueue(zip_context))["state"] == "succeeded"
    settings = settings.model_copy(update={"rerank_enabled": False})
    repository = catalog.snapshot()
    with LibraryRetriever(settings, embedder=runner.embedder, indexes=runner.indexes) as retriever:
        snapshot, context = sealed(retriever)
    freeze_retrieval(snapshot)
    meta = snapshot["catalog"][0]["metadata"]
    assert meta == repository.get_chunk(context["chunk_id"])["metadata"]
    assert meta["archive_path"] == str(path) and meta["archive_member"] == "before.txt"
    assert meta["archive_version"] and "staging" not in meta["source_path"]
    assert meta["source_path"] == str(path / "before.txt")
    assert str(path.parent) not in json.dumps(context, ensure_ascii=False).replace("\\\\", "\\")
    original = json.dumps(snapshot, sort_keys=True)
    run = dict(corpus="library", sent_catalog=snapshot["catalog"])
    access = LibraryAccess(settings)
    access.historical(run)
    assert not access.needs_review(run)
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("after.txt", payload)
    assert runner.run(enqueue(zip_context))["state"] == "succeeded"
    assert access.needs_review(run)
    access.historical(run)
    assert json.dumps(snapshot, sort_keys=True) == original
    catalog._connection.execute("UPDATE documents SET deleted=1 WHERE doc_id=?", (meta["doc_id"],))
    catalog._connection.commit()
    with pytest.raises(LibraryQueryError, match="LIBRARY_ACCESS_BLOCKED"):
        access.historical(run)


@pytest.mark.parametrize(
    "mutation",
    [
        "id",
        "hash",
        "scope",
        "path",
        "revision",
        "doc",
        "position",
        "chunk",
    ],
)
def test_synchronously_tampered_agent_evidence_is_rejected(engine, mutation):
    snapshot, _ = sealed(engine)
    row, item = snapshot["catalog"][0], snapshot["evidence"][0]
    if mutation == "id":
        row["id"] = item["evidence_id"] = "C" + "a" * 32 + "_1"
    elif mutation == "hash":
        row["parent_text_sha256"] = item["parent_text_sha256"] = "b" * 64
    elif mutation == "scope":
        item["scope"] = "chunk"
    elif mutation == "path":
        row["metadata"].pop("source_path")
    elif mutation == "revision":
        row["metadata"]["document_revision"] = True
    elif mutation == "doc":
        row["metadata"]["doc_id"] = "a" * 32
    elif mutation == "position":
        row["metadata"]["position_id"] = "invalid"
    else:
        item["chunk_id"] = "invalid"
    with pytest.raises(RetrievalFailure, match="RETRIEVAL_FAILED"):
        freeze_retrieval(snapshot)


def test_permission_change_during_planning_stops_without_fallback_or_generation(pipe):
    settings, start = pipe
    gateway = FakeGateway()

    def revoke(_):
        with Catalog(settings.data_dir) as catalog:
            identifier = catalog.snapshot().records()[0]["doc_id"]
            catalog._connection.execute(
                "UPDATE documents SET deleted=1 WHERE doc_id=?", (identifier,)
            )
            catalog._connection.commit()
        return SEARCH

    planner = ScriptPlanner([revoke])
    worker = start()
    with TestClient(
        create_app(
            settings, worker=worker, gateway=gateway, corpus="library", agent=PlannerLoop(planner)
        ),
        base_url="http://127.0.0.1:8765",
    ) as client:
        until(lambda: client.get("/ready").status_code == 200)
        response = client.post("/qa", json={"question": "库存规则"})
        assert response.status_code == 503, response.text
        assert response.json()["error_code"] == "LIBRARY_CORPUS_CHANGED"
        assert not gateway.calls and len(planner.calls) == 1
        assert not worker.active


def test_cleanup_failure_preserves_primary_error_and_trace(engine, monkeypatch):
    session = engine.tool_session()
    original = session.close

    def fail_close():
        original()
        raise RetrievalFailure("RETRIEVAL_TIMEOUT")

    monkeypatch.setattr(session, "close", fail_close)
    with pytest.raises(AgentError) as caught:
        PlannerLoop(ScriptPlanner([ToolError("LIBRARY_ACCESS_BLOCKED")])).run("库存", session)
    assert caught.value.code == "LIBRARY_ACCESS_BLOCKED"
    assert caught.value.trace()[-1] == dict(
        stage="agent_close", elapsed_ms=0, error_code="RETRIEVAL_TIMEOUT"
    )


def test_top_up_reads_the_fixed_retrievals_other_best_positions_into_the_selection(pipe):
    # #91 follow-up: the agent finished on one text; the fixed retrieval's other best
    # position is read into the selection too, a real read with the usual checks.
    settings, start = pipe
    topped = settings.model_copy(update={"agent_top_up": "on"})
    worker, gateway = start(), FakeGateway()
    planner = ScriptPlanner([SEARCH, read_previous, finish_previous])
    with TestClient(
        create_app(
            topped, worker=worker, gateway=gateway, corpus="library", agent=PlannerLoop(planner)
        ),
        base_url="http://127.0.0.1:8765",
    ) as client:
        until(lambda: client.get("/ready").status_code == 200)
        response = client.post("/qa", json={"question": "库存 AX-17 规则"})
        assert response.status_code == 200, response.text
        trace = client.get(f"/runs/{response.json()['request_id']}/trace").json()
        assert trace["agent"] == dict(protocol="readonly-agent-v1", mode="agent", top_up=1)
        assert trace["agent_retrieval"]["selected_count"] == 2
        sent = gateway.calls[0]
        assert "报销流程" in json.dumps(sent, ensure_ascii=False)
