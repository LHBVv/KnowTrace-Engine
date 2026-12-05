"""Versioned summary history, source revocation and frozen reconstruction."""

import json
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_conversation_api import create
from test_conversation_api import pipe as pipe_fixture
from test_conversation_api import session as session_fixture
from test_conversation_context import OWNER, synthetic_run
from test_conversation_context import graph as graph_fixture
from test_history_summary import receipt as summary_receipt
from test_intent_context import context as old_context
from test_qa_tasks import settled, submit

from kb_agent.grounding.grounded_answer import build_payload
from kb_agent.grounding.history_summary import make_summary_receipt
from kb_agent.grounding.intent_context import (
    INTENT_PROMPT,
    add_context,
    canonical_context,
    fit_context,
)
from kb_agent.grounding.qa_common import QAError
from kb_agent.llm.gateway import GatewayError
from kb_agent.qa.conversation_context import ContextReader, ConversationContext, capsule
from kb_agent.qa.conversations import ConversationError
from kb_agent.storage.catalog import Catalog
from kb_agent.storage.conversations import ConversationStore, context_receipt, context_run_digest
from kb_agent.storage.qa_runs import RunStore
from kb_agent.storage.run_artifacts import delete_run

graph = graph_fixture
pipe, session = pipe_fixture, session_fixture


def summary_run(store, *, retained=True):
    older, recent = (synthetic_run(store, number=i) for i in (1, 2))
    run = synthetic_run(store, [older, recent], number=3)
    saved = summary_receipt([older])
    saved["retained"] = retained
    run["memory"].update(version=2, recent_run_ids=[recent["request_id"]], summary=saved)
    run["sent_payload"] = build_payload(
        run["question"],
        run["sent_catalog"],
        "synthetic-local",
        memory=capsule(run["memory"], {r["request_id"]: r for r in (older, recent)}),
    )
    store.save(run)
    return older, recent, run


@pytest.mark.parametrize("retained", [False, True])
def test_summary_rebuild_is_offline_and_preserves_provenance(graph, retained):
    p, _, _ = graph
    older, recent, run = summary_run(p.store, retained=retained)
    reader = ContextReader(p)
    value = reader.context(run)
    assert value["version"] == "conversation-intent-v2"
    assert value["summary_turns"] == (
        run["memory"]["summary"]["result"]["turns"] if retained else []
    )
    assert set(reader.seen) == {older["request_id"], recent["request_id"]}
    assert reader.read(run["request_id"], OWNER) == run  # Full frozen answer reconstruction.
    body = json.loads(run["sent_payload"]["messages"][1]["content"])
    assert (
        "payload" not in body["intent_context"] and "source_run_ids" not in body["intent_context"]
    )
    assert "不是已确认事实" in run["sent_payload"]["messages"][0]["content"]


@pytest.mark.parametrize("retained", [False, True])
@pytest.mark.parametrize(
    "damage", ["blocked", "outdated", "deleted", "hash", "owner", "generation", "transitive"]
)
def test_summary_sources_are_rechecked_even_when_dropped(graph, retained, damage):
    p, blocked, outdated = graph
    older, _, run = summary_run(p.store, retained=retained)
    if damage == "blocked":
        blocked.add(older["request_id"])
    elif damage == "outdated":
        outdated.add(older["request_id"])
    elif damage == "deleted":
        p.store.mark_deleted(older["request_id"])
    else:
        if damage == "hash":
            older["question"] = "changed"
        elif damage == "owner":
            older["conversation"]["conversation_id"] = "d" * 32
        elif damage == "generation":
            older["conversation"]["generation"] += 1
        else:
            older["memory"]["consulted_run_ids"] = ["e" * 32]
            older["memory"]["consulted_sha256"] = {"e" * 32: "0" * 64}
        p.store.save(older)
        # Consistent rehashed receipts still cannot bypass source and owner checks.
        if damage != "hash":
            digest = context_run_digest(older)
            run["memory"]["consulted_sha256"][older["request_id"]] = digest
            run["memory"]["summary"]["source_sha256"][older["request_id"]] = digest
    with pytest.raises(ConversationError):
        ContextReader(p).context(run)


@pytest.mark.parametrize(
    "damage",
    [
        "result",
        "payload",
        "raw",
        "retained",
        "source",
        "duplicate",
        "hash",
        "earlier",
        "version",
        "extra",
    ],
)
def test_tampered_summary_receipt_cannot_reopen(graph, damage):
    p, _, _ = graph
    older, recent, run = summary_run(p.store)
    memory, saved = run["memory"], run["memory"]["summary"]
    if damage == "result":
        saved["result"]["turns"][0]["answer"] = ["forged answer"]
    elif damage == "payload":
        saved["payload"]["temperature"] = 0.3
    elif damage == "raw":
        saved["response"]["choices"][0]["finish_reason"] = "length"
    elif damage == "retained":
        saved["retained"] = 0
    elif damage == "source":
        saved["source_run_ids"] = [recent["request_id"]]
    elif damage == "duplicate":
        saved["source_run_ids"] *= 2
    elif damage == "hash":
        saved["source_sha256"][older["request_id"]] = "0" * 64
    elif damage == "earlier":
        memory["earlier_run_ids"] = [older["request_id"]]
    elif damage == "version":
        memory["version"] = True
    else:
        saved["untrusted"] = "extra"
    with pytest.raises(ConversationError):
        ContextReader(p).context(run)


@pytest.mark.parametrize("retained", [False, True])
def test_v2_cascade_preserves_all_consulted_sources(tmp_path, retained):
    data = tmp_path / "data"
    store = RunStore(data / "app-runs")
    older, recent, run = summary_run(store, retained=retained)
    child = synthetic_run(store, [run], number=4)
    with Catalog(data, initialize=True) as catalog:
        delete_run(catalog, data, older["request_id"])
    assert store.deleted_ids() == {r["request_id"] for r in (older, run, child)}
    assert store.load(recent["request_id"]) == recent


def test_v1_prompt_and_data_remain_unchanged():
    base = dict(messages=[dict(role="system", content="rules"), dict(role="user", content="{}")])
    result = add_context(base, old_context())
    assert result["messages"][0]["content"] == "rules\n" + INTENT_PROMPT
    assert json.loads(result["messages"][1]["content"]) == {"intent_context": old_context()}


def test_fit_drops_complete_summary_before_recent_without_generation():
    value = dict(
        old_context(),
        version="conversation-intent-v2",
        earlier_questions=[],
        summary_turns=[
            dict(question="旧问一", answer=["旧答一"]),
            dict(question="旧问二", answer=["旧答二"]),
        ],
    )
    seen = []

    def measure(candidate):
        seen.append(deepcopy(candidate))
        if candidate["summary_turns"] or candidate["recent_turns"]:
            raise GatewayError("LLM_CONTEXT_EXCEEDED")
        return dict(input_tokens=100, output_budget=1024)

    selected, _, report = fit_context(value, lambda v: v, measure)
    assert len(seen) == 3 and seen[1]["summary_turns"] == []
    assert seen[1]["recent_turns"] == value["recent_turns"]
    assert report["removed"] == dict(summary_turns=1, earlier_questions=0, recent_turns=1)
    assert selected["topic"] == value["topic"] and selected["constraints"] == value["constraints"]
    assert len(value["summary_turns"]) == 2


@pytest.mark.parametrize("damage", ["limit", "blank", "control", "extra", "both"])
def test_v2_context_is_bounded_and_cannot_mix_two_older_context_forms(damage):
    value = dict(
        old_context(),
        version="conversation-intent-v2",
        earlier_questions=[],
        summary_turns=[dict(question="旧问", answer=["旧答"])],
    )
    if damage == "limit":
        value["summary_turns"][0]["answer"] = ["x" * 599]
    elif damage == "blank":
        value["summary_turns"][0]["question"] = " "
    elif damage == "control":
        value["summary_turns"][0]["answer"] = ["bad\x00"]
    elif damage == "extra":
        value["summary_turns"][0]["evidence_ids"] = ["E99.S1"]
    else:
        value["earlier_questions"] = ["duplicate history"]
    with pytest.raises(QAError):
        canonical_context(value)


def test_attach_and_final_drop_keep_receipt_and_recheck_conversation(graph, tmp_path):
    p, blocked, _ = graph
    p.settings = SimpleNamespace(data_dir=tmp_path / "library")
    with Catalog(p.settings.data_dir, initialize=True):
        pass
    with ConversationStore(p.settings.data_dir) as store:
        meta = store.create("自编讨论", project_scope="分组甲")
    owner = {k: meta[k] for k in OWNER}
    rows = [synthetic_run(p.store, owner=owner, number=i) for i in range(4)]
    ctx = ConversationContext(p, owner, meta, rows, 0, lambda: None)
    saved = summary_receipt(rows[:1])
    ctx.attach_summary(saved)
    saved["result"]["turns"].clear()  # Caller mutation cannot change the attached receipt.
    assert ctx.context()["summary_turns"]

    def measure(value, **kw):
        if value["summary_turns"]:
            raise GatewayError("LLM_CONTEXT_EXCEEDED")
        return dict(input_tokens=100, output_budget=1024)

    p.gateway = SimpleNamespace(measure_bounded=measure)
    selected, _ = ctx.fit(
        lambda v: v, token_limit=4096, deadline=1, cancelled=lambda: False, final=True
    )
    stored = context_receipt(ctx.value())
    assert not selected["summary_turns"] and stored["summary"]["retained"] is False
    assert len(stored["consulted_run_ids"]) == 4 and stored["earlier_run_ids"] == []
    assert ctx.report["final_retained"] == 3 and ctx.report["final_dropped"] == 1
    with pytest.raises(ConversationError):
        ctx.attach_summary(summary_receipt(rows[:1]))
    blocked.add(rows[0]["request_id"])
    with pytest.raises(ConversationError):
        ctx.check()
    blocked.clear()
    with ConversationStore(p.settings.data_dir) as store:
        store.clear(owner["conversation_id"], owner["revision"])
    with pytest.raises(ConversationError, match="CONVERSATION_CHANGED"):
        ctx.check()


@pytest.mark.parametrize("retained", [False, True])
def test_summary_history_all_public_readers_reauthorize(session, retained):
    client, app, gateway = session
    c = create(client)
    ids = []
    for _ in range(2):
        rid = submit(client, conversation_id=c["conversation_id"])
        assert settled(client, rid)["state"] == "completed"
        ids.append(rid)
    older, run = (app.state.pipeline.store.load(rid) for rid in ids)
    saved = summary_receipt([older])
    saved["retained"] = retained
    run["memory"].update(version=2, recent_run_ids=[], summary=saved)
    run["sent_payload"] = build_payload(
        run["question"],
        run["sent_catalog"],
        run["sent_payload"]["model"],
        memory=capsule(run["memory"], {older["request_id"]: older}),
    )
    app.state.pipeline.store.save(run)
    calls_before = len(gateway.calls)
    paths = [
        f"/runs/{ids[1]}",
        *[f"/runs/{ids[1]}{s}" for s in ("/trace", "/process", "/citations/E1.S1")],
    ]
    assert app.state.pipeline.result(ids[1])["request_id"] == ids[1]
    for path in paths[1:]:
        assert client.get(path).status_code == 200
    app.state.pipeline.store.mark_deleted(ids[0])
    for path in paths[1:]:
        assert client.get(path).json()["error_code"] == "CONVERSATION_CONTEXT_UNAVAILABLE"
    assert (
        client.get("/conversations/" + c["conversation_id"]).json()["turns"][-1]["error_code"]
        == "CONVERSATION_HISTORY_UNAVAILABLE"
    )
    assert len(gateway.calls) == calls_before


@pytest.mark.parametrize("selected_count", [0, 1, 3])
@pytest.mark.parametrize("drop", [False, True])
def test_summary_report_counts_projected_turns_but_keeps_all_dependencies(
    graph, selected_count, drop
):
    p, _, _ = graph
    rows = [synthetic_run(p.store, number=i) for i in range(6)]
    ctx = ConversationContext(
        p, OWNER, dict(project_scope="分组甲", topic="", constraints=""), rows, 0, lambda: None
    )
    ctx.check = lambda: None  # This case isolates projection counts; lifecycle is tested above.
    saved = summary_receipt(rows[:3])
    raw = dict(
        choices=[
            dict(
                finish_reason="stop",
                message=dict(
                    content=json.dumps(
                        dict(selected_ids=[f"T{i}.A1" for i in range(1, selected_count + 1)])
                    )
                ),
            )
        ]
    )
    saved = make_summary_receipt(rows[:3], saved["payload"], raw, saved["metadata"])
    ctx.attach_summary(saved)
    assert ctx.report["available"] == ctx.report["final_retained"] == 3 + selected_count

    def measure(value, **kw):
        if drop and value["summary_turns"]:
            raise GatewayError("LLM_CONTEXT_EXCEEDED")
        return dict(input_tokens=100, output_budget=1024)

    p.gateway = SimpleNamespace(measure_bounded=measure)
    ctx.fit(lambda v: v, token_limit=4096, deadline=1, cancelled=lambda: False, final=True)
    assert ctx.report["final_retained"] == 3 + (0 if drop else selected_count)
    assert ctx.report["final_dropped"] == (selected_count if drop else 0)
    assert len(ctx.value()["consulted_run_ids"]) == 6
    assert len(ctx.value()["summary"]["source_run_ids"]) == 3
