"""One local summary, no retries, using the original planning allowance."""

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
from test_history_summary import response
from test_qa_tasks import settled, submit

from kb_agent.agents.loop import AgentError, AgentLimits
from kb_agent.llm.gateway import GatewayError
from kb_agent.qa.conversation_context import ConversationContext
from kb_agent.qa.conversations import ConversationError
from kb_agent.qa.pipeline import PipelineError
from kb_agent.qa.summary_generation import prepare_summary
from kb_agent.qa.tasks import RequestControl
from kb_agent.storage.catalog import Catalog
from kb_agent.storage.conversations import ConversationStore
from kb_agent.storage.qa_runs import RunStoreError

graph, pipe, session = graph_fixture, pipe_fixture, session_fixture


def counts():
    return dict(
        input_tokens=200, output_budget=256, context_tokens=4096, preflight_ms=1, generation_ms=10
    )


@pytest.fixture
def summary(graph, tmp_path):
    p, blocked, _ = graph
    p.settings = SimpleNamespace(
        data_dir=tmp_path / "library",
        context_tokens=4096,
        model_alias="synthetic-local",
        max_output_tokens=1024,
    )
    with Catalog(p.settings.data_dir, initialize=True):
        pass
    with ConversationStore(p.settings.data_dir) as store:
        meta = store.create("自编讨论", project_scope="分组甲")
    owner = {k: meta[k] for k in OWNER}
    control = RequestControl("agent")
    rows = [synthetic_run(p.store, owner=owner, number=i) for i in range(4)]
    control.memory = ConversationContext(p, owner, meta, rows, 0, control.check)
    p.agent = SimpleNamespace(limits=AgentLimits())
    record = dict(
        trace=[], memory=control.memory.value(), memory_context=dict(control.memory.report)
    )
    calls, hooks = [], []

    def complete(payload, **options):
        calls.append((deepcopy(payload), options))
        options["observer"](True)
        for hook in hooks:
            hook()
        options["observer"](False)
        return response(["T1.A1"]), counts()

    p.gateway = SimpleNamespace(complete_bounded=complete)
    return SimpleNamespace(
        p=p, blocked=blocked, control=control, rows=rows, record=record, calls=calls, hooks=hooks
    )


@pytest.mark.parametrize("output_limit", [256, 1024])
def test_one_summary_uses_original_budget_and_attaches_frozen_v2(summary, output_limit):
    s = summary
    s.p.settings.max_output_tokens = output_limit
    prepare_summary(s.p, s.control, s.record)
    budget = s.control.planning_budget
    assert budget.steps == 1 and budget.reserved_tokens == 456
    assert s.calls[0][1]["token_limit"] == 4096
    assert s.calls[0][1]["deadline"] == budget.deadline
    assert s.record["memory"]["version"] == 2
    assert s.record["summary_attempt"]["state"] == "completed"
    assert "completed_reply" not in s.record["summary_attempt"]
    assert s.record["summary_attempt"]["source_run_ids"] == [s.rows[0]["request_id"]]
    assert not s.control.model_uncertain
    trace = json.dumps(s.record["trace"], ensure_ascii=False)
    assert s.rows[0]["question"] not in trace and s.rows[0]["request_id"] not in trace
    with pytest.raises(AgentError, match="AGENT_INVALID"):
        prepare_summary(s.p, s.control, s.record)
    assert len(s.calls) == 1


@pytest.mark.parametrize("limit", [dict(max_steps=1), dict(max_tokens=1200)])
def test_insufficient_finish_reservation_skips_without_model_call(summary, limit):
    s = summary
    s.p.agent.limits = AgentLimits(**limit)
    prepare_summary(s.p, s.control, s.record)
    assert not s.calls and s.control.planning_budget.steps == 0
    assert s.record["summary_attempt"]["reason"] == "budget"
    assert s.record["memory"]["version"] == 1


def test_lower_configured_output_limit_skips_optional_summary(summary):
    s = summary
    s.p.settings.max_output_tokens = 128
    prepare_summary(s.p, s.control, s.record)
    assert not s.calls and s.control.planning_budget.steps == 0
    assert s.record["summary_attempt"]["reason"] == "output_limit"


@pytest.mark.parametrize("code", ["LLM_CONTEXT_EXCEEDED", "LLM_TOKEN_BUDGET_EXCEEDED"])
def test_capacity_preflight_consumes_one_step_and_preserves_excerpt(summary, code):
    s = summary

    def capacity(*args, **kwargs):
        s.calls.append(1)
        raise GatewayError(code)

    s.p.gateway.complete_bounded = capacity
    prepare_summary(s.p, s.control, s.record)
    assert len(s.calls) == 1 and s.control.planning_budget.steps == 1
    assert s.control.planning_budget.reserved_tokens == 0 and not s.control.model_uncertain
    assert s.record["memory"]["version"] == 1
    assert s.record["summary_attempt"]["state"] == "skipped"
    assert s.record["summary_attempt"]["reason"] == code


@pytest.mark.parametrize("invalid", ["unknown", "truncated", "too_large", "nonfinite"])
def test_complete_invalid_reply_is_charged_and_not_retried(summary, invalid):
    s = summary
    raw = response(["unknown"])
    if invalid == "truncated":
        raw["choices"][0]["finish_reason"] = "length"
    elif invalid == "too_large":
        raw["padding"] = "x" * (128 * 1024)
    elif invalid == "nonfinite":
        raw["usage"] = float("nan")

    def complete(*args, **kw):
        s.calls.append(1)
        return raw, counts()

    s.p.gateway.complete_bounded = complete
    prepare_summary(s.p, s.control, s.record)
    assert len(s.calls) == 1 and s.control.planning_budget.reserved_tokens == 456
    assert s.record["memory"]["version"] == 1
    attempt = s.record["summary_attempt"]
    assert attempt["state"] == "discarded" and attempt["reason"] == "invalid_selection"
    assert ("completed_reply" in attempt) == (invalid in {"unknown", "truncated"})
    assert "completed_reply" not in json.dumps(s.record["trace"])


@pytest.mark.parametrize("reason", ["cancel", "source", "conversation", "deadline"])
def test_completed_reply_is_charged_before_late_terminal_change(summary, reason):
    s = summary

    def change():
        if reason == "cancel":
            s.control.cancel()
        elif reason == "source":
            s.blocked.add(s.rows[0]["request_id"])
        elif reason == "conversation":
            with ConversationStore(s.p.settings.data_dir) as store:
                store.clear(s.control.memory.owner["conversation_id"], 0)
        else:
            s.control.planning_budget.deadline = 0

    s.hooks.append(change)
    with pytest.raises((AgentError, ConversationError, PipelineError)):
        prepare_summary(s.p, s.control, s.record)
    assert s.control.planning_budget.reserved_tokens == 456 and len(s.calls) == 1
    assert s.record["summary_attempt"]["state"] == "failed"
    assert "completed_reply" in s.record["summary_attempt"]
    assert s.record["memory"]["version"] == 1


@pytest.mark.parametrize("code", ["LLM_CONNECTION_FAILED", "LLM_TIMEOUT", "LLM_RESPONSE_INVALID"])
def test_uncertain_reply_is_terminal_and_keeps_recovery_gate(summary, code):
    s = summary

    def fail():
        raise GatewayError(code)

    s.hooks.append(fail)
    with pytest.raises(GatewayError, match=code):
        prepare_summary(s.p, s.control, s.record)
    assert s.control.model_uncertain and len(s.calls) == 1
    assert s.control.planning_budget.steps == 1 and s.control.planning_budget.reserved_tokens == 0
    assert s.record["summary_attempt"]["state"] == "failed"


@pytest.mark.parametrize("result", ["capacity", "complete"])
def test_unclosed_model_observer_never_allows_continuation(summary, result):
    s = summary

    def uncertain(*args, **kw):
        kw["observer"](True)
        if result == "capacity":
            raise GatewayError("LLM_CONTEXT_EXCEEDED")
        return response(["unknown"]), counts()

    s.p.gateway.complete_bounded = uncertain
    with pytest.raises(GatewayError):
        prepare_summary(s.p, s.control, s.record)
    assert s.control.model_uncertain and s.record["summary_attempt"]["state"] == "failed"
    assert s.control.planning_budget.reserved_tokens == (456 if result == "complete" else 0)


@pytest.mark.parametrize(
    "change", [dict(input_tokens=True), dict(output_budget=1024), dict(context_tokens=0)]
)
def test_invalid_gateway_accounting_is_terminal(summary, change):
    s = summary
    s.p.gateway.complete_bounded = lambda *a, **k: (response(["T1.A1"]), dict(counts(), **change))
    with pytest.raises(AgentError, match="AGENT_METADATA_INVALID"):
        prepare_summary(s.p, s.control, s.record)
    assert s.record["summary_attempt"]["state"] == "failed"
    assert "completed_reply" in s.record["summary_attempt"]


@pytest.mark.parametrize(
    "strategy, selected", [("fixed", ["T1.A1"]), ("agent", ["T1.A1"]), ("agent", [])]
)
def test_actual_pipeline_summarizes_only_agent_and_reopens_without_generation(
    session, strategy, selected
):
    client, app, gateway = session
    conversation = create(client, topic="自编库存 AX-17")
    for _ in range(4):
        rid = submit(client, conversation_id=conversation["conversation_id"], strategy="fixed")
        assert settled(client, rid)["state"] == "completed"
    original = gateway.complete_bounded
    calls = []

    def routed(payload, **options):
        if payload["response_format"]["json_schema"]["name"] != "history_summary_extract_v1":
            return original(payload, **options)
        calls.append(deepcopy(payload))
        options["observer"](True)
        options["observer"](False)
        return response(selected), counts()

    gateway.complete_bounded = routed
    rid = submit(client, conversation_id=conversation["conversation_id"], strategy=strategy)
    result = settled(client, rid)
    assert result["state"] == "completed", result
    run = app.state.pipeline.store.load(rid)
    assert run["memory"]["version"] == (2 if strategy == "agent" and selected else 1)
    assert len(calls) == (1 if strategy == "agent" else 0)
    if calls:
        assert [t["step"] for t in run["trace"] if t["stage"] == "agent_plan"] == [2, 3, 4]
        context = json.loads(run["sent_payload"]["messages"][1]["content"])["intent_context"]
        attempt = run["summary_attempt"]
        if selected:
            assert attempt["state"] == "completed" and context["summary_turns"]
        else:
            assert attempt["state"] == "discarded" and attempt["reason"] == "empty_selection"
            assert attempt["completed_reply"]["response"] == response([])
            assert context["earlier_questions"]
            assert run["memory"]["earlier_run_ids"] == attempt["source_run_ids"]
            assert (
                run["memory"]["consulted_sha256"][attempt["source_run_ids"][0]]
                == attempt["source_sha256"][attempt["source_run_ids"][0]]
            )
            event = next(t for t in run["trace"] if t["stage"] == "memory_summary")
            assert event["reserved_tokens"] == 456
    before = len(gateway.calls)
    assert app.state.pipeline.result(rid)["request_id"] == rid
    assert client.get(f"/runs/{rid}/trace").status_code == 200
    assert len(gateway.calls) == before


@pytest.mark.parametrize("failure", ["save", "uncertain"])
def test_pipeline_stops_before_planning_when_summary_cannot_be_safely_recorded(
    session, monkeypatch, failure
):
    client, app, gateway = session
    conversation = create(client, topic="自编库存 AX-17")
    for _ in range(4):
        rid = submit(client, conversation_id=conversation["conversation_id"], strategy="fixed")
        assert settled(client, rid)["state"] == "completed"
    original = gateway.complete_bounded
    calls = []

    def routed(payload, **options):
        if payload["response_format"]["json_schema"]["name"] != "history_summary_extract_v1":
            return original(payload, **options)
        calls.append(deepcopy(payload))
        options["observer"](True)
        if failure == "uncertain":
            raise GatewayError("LLM_TIMEOUT")
        options["observer"](False)
        return response(["T1.A1"]), counts()

    gateway.complete_bounded = routed
    store = app.state.pipeline.store
    save = store.save

    def fail_before_next_model(run):
        if "summary_attempt" in run and run["state"] not in {"failed", "cancelled"}:
            raise RunStoreError("RUN_STORAGE_FAILED")
        return save(run)

    if failure == "save":
        monkeypatch.setattr(store, "save", fail_before_next_model)
    before = len(gateway.calls)
    rid = submit(client, conversation_id=conversation["conversation_id"], strategy="agent")
    result = settled(client, rid)
    assert result["state"] == "failed" and len(calls) == 1
    assert len(gateway.calls) == before and not app.state.pipeline.agent.planner.calls
    assert result["error_code"] == ("RUN_STORAGE_FAILED" if failure == "save" else "LLM_TIMEOUT")
    assert not app.state.pipeline.recovery_required  # #22 0f
    assert store.load(rid)["summary_attempt"]["state"] == (
        "completed" if failure == "save" else "failed"
    )
