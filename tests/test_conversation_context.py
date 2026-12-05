"""Synthetic multi-turn dependency, source invalidation and local intent checks."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_conversation_api import create
from test_conversation_api import pipe as pipe_fixture
from test_conversation_api import session as session_fixture
from test_grounded_answer import response
from test_qa_tasks import settled, submit

from kb_agent.grounding.grounded_answer import build_payload, make_catalog, resolve_answer
from kb_agent.llm.gateway import GatewayError
from kb_agent.qa.conversation_context import ContextReader, ConversationContext, capsule
from kb_agent.qa.conversations import ConversationError
from kb_agent.qa.pipeline import PipelineError
from kb_agent.storage.catalog import Catalog
from kb_agent.storage.conversations import ConversationStore, context_run_digest
from kb_agent.storage.database import StorageError
from kb_agent.storage.qa_runs import RunStore
from kb_agent.storage.run_artifacts import (
    delete_run,
    resume_conversation_deletions,
)

pipe, session = pipe_fixture, session_fixture

OWNER = dict(conversation_id="c" * 32, generation=0, revision=0)


def synthetic_run(store, parents=(), *, owner=None, number=1):
    catalog = make_catalog(
        [dict(text="自编设备甲位于一区。", metadata=dict(source_id="doc", location="1"))]
    )
    identifier = uuid4().hex
    memory = dict(
        version=1,
        project_scope="分组甲",
        topic="设备甲",
        constraints="保留限定",
        consulted_run_ids=[p["request_id"] for p in parents],
        consulted_sha256={p["request_id"]: context_run_digest(p) for p in parents},
        recent_run_ids=[p["request_id"] for p in parents],
        earlier_run_ids=[],
    )
    context = capsule(memory, {p["request_id"]: p for p in parents})
    question = f"自编问题{number}"
    payload = build_payload(question, catalog, "synthetic-local", memory=context)
    raw = response(["E1.S1"], text="设备甲位于一区。")
    answer = resolve_answer(raw, catalog, payload, _payload_builder=lambda *args: payload)
    run = dict(
        request_id=identifier,
        snapshot_id=uuid4().hex,
        corpus="library",
        state="completed",
        question=question,
        conversation=owner or dict(OWNER),
        memory=memory,
        sent_catalog=catalog,
        sent_payload=payload,
        raw_response=raw,
        answer=answer,
    )
    store.save(run)
    return run


@pytest.fixture
def graph(tmp_path):
    store = RunStore(tmp_path / "runs")
    blocked, outdated = set(), set()

    def access(run, **kwargs):
        if run["request_id"] in blocked:
            raise PipelineError("LIBRARY_ACCESS_BLOCKED")

    pipeline = SimpleNamespace(
        store=store,
        _raw_historical_access=access,
        library_access=SimpleNamespace(needs_review=lambda run: run["request_id"] in outdated),
    )
    return pipeline, blocked, outdated


def test_dependency_diamond_reuses_parsed_nodes_but_rechecks_new_read(graph):
    p, blocked, outdated = graph
    a = synthetic_run(p.store)
    b = synthetic_run(p.store, [a], number=2)
    c = synthetic_run(p.store, [a], number=3)
    d = synthetic_run(p.store, [b, c], number=4)
    reader = ContextReader(p)
    result = reader.context(d)
    assert len(reader.seen) == 3 and len(result["recent_turns"]) == 2
    outdated.add(a["request_id"])
    with pytest.raises(ConversationError):
        ContextReader(p).context(d)
    outdated.clear()
    blocked.add(a["request_id"])
    with pytest.raises(ConversationError):
        ContextReader(p).context(d)


@pytest.mark.parametrize(
    "change", ["generation", "conversation", "bytes", "deleted", "final_ids", "version", "cycle"]
)
def test_forged_or_stale_dependency_is_rejected(graph, change):
    p, _, _ = graph
    a = synthetic_run(p.store)
    b = synthetic_run(p.store, [a], number=2)
    if change == "generation":
        a["conversation"]["generation"] += 1
    elif change == "conversation":
        a["conversation"]["conversation_id"] = "d" * 32
    elif change == "bytes":
        a["question"] = "changed original"
    elif change == "deleted":
        p.store.mark_deleted(a["request_id"])
    elif change == "final_ids":
        b["memory"]["recent_run_ids"] = [uuid4().hex]
    elif change == "version":
        b["memory"]["version"] = True
    else:
        a["memory"]["consulted_run_ids"] = [a["request_id"]]
        a["memory"]["consulted_sha256"] = {a["request_id"]: "0" * 64}
    if change != "deleted":
        p.store.save(a)
    with pytest.raises(ConversationError):
        ContextReader(p).context(b)


def test_dependency_depth_is_bounded_without_truncating_ancestors(graph):
    p, _, _ = graph
    current = synthetic_run(p.store)
    for number in range(27):
        current = synthetic_run(p.store, [current], number=number)
    with pytest.raises(ConversationError):
        ContextReader(p).context(current)


def test_cached_shared_tail_cannot_bypass_depth_bound(graph, monkeypatch):
    p, _, _ = graph
    monkeypatch.setattr(ContextReader, "MAX_DEPTH", 3)
    a = synthetic_run(p.store)
    b = synthetic_run(p.store, [a])
    c = synthetic_run(p.store, [b])
    d = synthetic_run(p.store, [c])
    root = synthetic_run(p.store, [c, d])
    with pytest.raises(ConversationError):
        ContextReader(p).context(root)


def test_failed_nodes_still_consume_read_budget(graph, monkeypatch):
    p, blocked, _ = graph
    monkeypatch.setattr(ContextReader, "MAX_NODES", 3)
    rows = [synthetic_run(p.store) for _ in range(4)]
    blocked.update(r["request_id"] for r in rows)
    calls, load = [], p.store.load

    def record(rid):
        calls.append(rid)
        return load(rid)

    monkeypatch.setattr(p.store, "load", record)
    reader = ContextReader(p)
    for row in rows:
        with pytest.raises(ConversationError):
            reader.read(row["request_id"], OWNER)
    assert len(calls) == 3


def test_context_capture_keeps_original_question_and_fresh_evidence(session):
    client, app, gateway = session
    conversation = create(client, topic="AX-17", project_scope="甲", constraints="保留适用条件")
    cid = conversation["conversation_id"]
    first = submit(client, conversation_id=cid, question="自编库存 AX-17 要求")
    assert settled(client, first)["state"] == "completed"
    second = submit(client, conversation_id=cid, question="它有哪些要求？")
    assert settled(client, second)["state"] == "completed"
    run = app.state.pipeline.store.load(second)
    sent = json.loads(run["sent_payload"]["messages"][1]["content"])
    assert run["question"] == sent["question"] == "它有哪些要求？"
    assert sent["intent_context"]["recent_turns"][0]["question"] == "自编库存 AX-17 要求"
    assert run["memory"]["consulted_run_ids"] == [first]
    assert run["snapshot_id"] != app.state.pipeline.store.load(first)["snapshot_id"]
    assert app.state.pipeline.result(second)["request_id"] == second
    trace = client.get(f"/runs/{second}/trace").json()
    assert trace["memory_context"]["final_retained"] == 1
    assert "intent_context" not in json.dumps(trace) and first not in json.dumps(trace)


def test_final_budget_drop_preserves_consulted_guard_in_all_readers(session):
    client, app, gateway = session
    c = create(client)
    first = submit(client, conversation_id=c["conversation_id"])
    assert settled(client, first)["state"] == "completed"
    measure = gateway.measure_bounded

    def smaller(payload, **control):
        if json.loads(payload["messages"][1]["content"])["intent_context"]["recent_turns"]:
            raise GatewayError("LLM_CONTEXT_EXCEEDED")
        return measure(payload, **control)

    gateway.measure_bounded = smaller
    second = submit(client, conversation_id=c["conversation_id"])
    assert settled(client, second)["state"] == "completed"
    run = app.state.pipeline.store.load(second)
    assert run["memory"]["recent_run_ids"] == [] and run["memory"]["consulted_run_ids"] == [first]
    app.state.pipeline.store.mark_deleted(first)
    with pytest.raises(PipelineError, match="CONVERSATION_CONTEXT_UNAVAILABLE"):
        app.state.pipeline.result(second)
    for suffix in ("/trace", "/process", "/citations/E1.S1"):
        result = client.get(f"/runs/{second}{suffix}")
        assert result.json()["error_code"] == "CONVERSATION_CONTEXT_UNAVAILABLE"
    detail = client.get("/conversations/" + c["conversation_id"]).json()
    assert all(t.get("error_code") == "CONVERSATION_HISTORY_UNAVAILABLE" for t in detail["turns"])


def test_clear_and_another_conversation_do_not_reuse_old_context(session):
    client, app, _ = session
    c = create(client, topic="旧对象", project_scope="甲")
    first = submit(client, conversation_id=c["conversation_id"])
    assert settled(client, first)["state"] == "completed"
    second = submit(client, conversation_id=c["conversation_id"])
    assert settled(client, second)["state"] == "completed"
    assert (
        client.post(
            "/conversations/" + c["conversation_id"] + "/clear", json=dict(revision=0)
        ).status_code
        == 200
    )
    assert app.state.pipeline.result(second)["request_id"] == second
    other = create(client, topic="另一个对象", project_scope="乙")
    for row in (c, other):
        rid = submit(client, conversation_id=row["conversation_id"])
        assert settled(client, rid)["state"] == "completed"
        record = app.state.pipeline.store.load(rid)
        assert record["memory"]["consulted_run_ids"] == []
    assert app.state.pipeline.store.load(rid)["memory"]["topic"] == "另一个对象"


def test_capture_skips_over_budget_candidates_without_poisoning_selected_union(
    session, monkeypatch
):
    client, app, _ = session
    c = create(client)
    owner = {k: c[k] for k in OWNER}
    p = app.state.pipeline
    # Independent valid turns: the newest can fit, the other must be reported skipped.
    first = submit(client, conversation_id=c["conversation_id"])
    assert settled(client, first)["state"] == "completed"
    row = p.store.load(first)
    row["request_id"] = uuid4().hex
    p.store.save(row)
    with ConversationStore(p.settings.data_dir) as store:
        assert store.append(**owner, run_id=row["request_id"])
    monkeypatch.setattr(ContextReader, "MAX_NODES", 1)
    context = ConversationContext.capture(p, owner, "自编问题")
    assert context.value()["consulted_run_ids"] == [row["request_id"]]
    assert context.report["skipped"] == 1
    context.check()


def test_cascade_revokes_all_descendants_before_cleanup_and_resumes(tmp_path, monkeypatch):
    data = tmp_path / "data"
    store = RunStore(data / "app-runs")
    a = synthetic_run(store)
    b = synthetic_run(store, [a])
    c = synthetic_run(store, [a])
    d = synthetic_run(store, [b, c])
    other = synthetic_run(store)
    ids = {r["request_id"] for r in (a, b, c, d)}
    with Catalog(data, initialize=True) as catalog:
        with monkeypatch.context() as patch:
            patch.setattr(RunStore, "remove_record", lambda *a: (_ for _ in ()).throw(OSError()))
            with pytest.raises(StorageError, match="RUN_DELETE_FAILED"):
                delete_run(catalog, data, a["request_id"])
        assert ids <= store.deleted_ids()
        assert all(store._path(rid).exists() for rid in ids)
        resume_conversation_deletions(catalog, data)
        assert all(not store._path(rid).exists() for rid in ids)
        assert store.load(other["request_id"]) == other


def test_failed_first_run_marker_still_denies_deleted_conversation_history(session, monkeypatch):
    client, app, _ = session
    c = create(client)
    ids = []
    for _ in range(2):
        rid = submit(client, conversation_id=c["conversation_id"])
        assert settled(client, rid)["state"] == "completed"
        ids.append(rid)
    with monkeypatch.context() as patch:
        patch.setattr(RunStore, "mark_deleted", lambda *a: (_ for _ in ()).throw(OSError()))
        result = client.request(
            "DELETE", "/conversations/" + c["conversation_id"], json=dict(revision=0)
        )
        assert result.status_code != 200
    assert not app.state.pipeline.store.deleted_ids()
    for rid in ids:
        with pytest.raises(PipelineError):
            app.state.pipeline.result(rid)
        assert "error_code" in client.get(f"/runs/{rid}/trace").json()
    assert (
        client.request(
            "DELETE", "/conversations/" + c["conversation_id"], json=dict(revision=0)
        ).status_code
        == 200
    )


def test_separate_history_reader_observes_live_public_policy_change(tmp_path, monkeypatch):
    from kb_agent.network.control import WebError
    from kb_agent.network.credentials import EnvCredential
    from kb_agent.network.policy import NetworkPolicy
    from kb_agent.network.service import NetworkService, StoredHistoryAccess

    def forbidden(*args, **kwargs):
        raise AssertionError("history must never read keys or start a network request")

    monkeypatch.setattr(EnvCredential, "read_for_request", forbidden)
    monkeypatch.setattr("kb_agent.network.service.NetworkBackend", forbidden)
    network = NetworkService(tmp_path / "network", key_env="KNOWTRACE_TEST_SEARCH_KEY")
    network.configure(network.state()["revision"], NetworkPolicy(enabled=True))
    reader = StoredHistoryAccess(tmp_path / "network").historical_reader(uuid4().hex)
    reader.check()
    network.configure(network.state()["revision"], NetworkPolicy(enabled=False))
    with pytest.raises(WebError, match="WEB_ACCESS_BLOCKED"):
        reader.check()
