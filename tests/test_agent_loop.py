"""Scripted planning over synthetic persistent content, never real models."""

import json
import sys
import threading
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_agent_tools import engine as engine_fixture
from test_library_qa import library as library_fixture
from test_library_qa import publish_next

from kb_agent.agents import loop
from kb_agent.agents.loop import AgentError, AgentLimits, PlannerLoop, planning_budget
from kb_agent.agents.tools import ToolError
from kb_agent.llm.gateway import GatewayError
from kb_agent.qa.conversations import ConversationError
from kb_agent.qa.pipeline import PipelineError
from kb_agent.qa.tasks import RequestControl
from kb_agent.retrieval.library import LibraryQueryError
from kb_agent.retrieval.runtime import RetrievalFailure
from kb_agent.storage.catalog import Catalog

engine, library = engine_fixture, library_fixture


def action(tool, **arguments):
    return dict(tool=tool, arguments=arguments)


SEARCH = action("keyword_search", query="AX-17 库存")


def read_previous(observations):
    return action("read_context", ref_id=observations[-1]["result"]["data"]["hits"][0]["ref_id"])


def finish_previous(observations):
    return action(
        "finish",
        status="sufficient",
        context_ids=[observations[-1]["result"]["data"]["context"]["context_id"]],
    )


def read_first(observations):
    return action("read_context", ref_id=observations[0]["result"]["data"]["hits"][0]["ref_id"])


class ScriptPlanner:
    def __init__(self, actions, *, metadata=None):
        self.actions, self.calls = iter(actions), []
        self.metadata = metadata if metadata is not None else dict(input_tokens=4, output_budget=8)

    def plan(self, question, observations, **control):
        self.calls.append(dict(question=question, observations=observations, **control))
        item = next(self.actions)
        if isinstance(item, Exception):
            raise item
        if callable(item):
            item = item(observations)
        content = item if type(item) is str else json.dumps(item, ensure_ascii=False)
        return dict(
            choices=[dict(finish_reason="stop", message=dict(content=content))]
        ), self.metadata


class FinishingPlanner(ScriptPlanner):
    """A capable injected planner; the shared action script covers both phases."""

    def finish(self, question, observations, **control):
        try:
            return super().plan(question, observations, **control)
        finally:
            self.calls[-1]["finish_only"] = True


def test_preparation_and_planning_share_steps_tokens_and_deadline(engine, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(loop.time, "monotonic", lambda: clock[0])
    control = RequestControl("agent")
    limits = AgentLimits(max_steps=4, max_tokens=2000)
    budget = planning_budget(limits, control)
    assert budget.begin_step() == 1
    budget.reserve(356, 976)  # Preparation input + its full 256-token output.
    clock[0] += 20
    planner = FinishingPlanner([SEARCH, read_previous, finish_previous])
    result = PlannerLoop(planner, limits=limits).run(
        "自编库存", engine.tool_session(), control=control
    )
    assert result.mode == "agent" and control.planning_budget is budget
    assert budget.steps == 4 and budget.reserved_tokens == 392
    assert [row["step"] for row in result.trace() if row["stage"] == "agent_plan"] == [2, 3, 4]
    assert [call["token_limit"] for call in planner.calls] == [620, 608, 1620]
    assert all(call["deadline"] == 220.0 for call in planner.calls)
    assert planner.calls[-1]["finish_only"]


@pytest.mark.parametrize("exhaustion", ["steps", "allowance", "time"])
def test_exhausted_shared_allowance_never_restarts_planning(engine, monkeypatch, exhaustion):
    clock = [100.0]
    monkeypatch.setattr(loop.time, "monotonic", lambda: clock[0])
    control = RequestControl("agent")
    limits = AgentLimits(max_steps=1 if exhaustion == "steps" else 8, max_tokens=512, seconds=5)
    budget = planning_budget(limits, control)
    budget.begin_step()
    budget.reserve(512 if exhaustion == "allowance" else 256, 512)
    if exhaustion == "time":
        clock[0] += 6
    session = engine.tool_session()
    fallback, calls = fixed_callback(session)
    planner = ScriptPlanner([SEARCH])
    result = PlannerLoop(planner, limits=limits).run(
        "自编问题", session, control=control, fallback=fallback
    )
    assert result.mode == "fallback" and len(calls) == 1 and not planner.calls
    assert (
        result.trace()[-1]["reason"]
        == {
            "steps": "AGENT_STEP_LIMIT",
            "allowance": "AGENT_TOKEN_LIMIT",
            "time": "AGENT_TIME_LIMIT",
        }[exhaustion]
    )
    assert budget.deadline == 105.0
    assert result.trace()[0]["reserved_tokens"] == (512 if exhaustion == "allowance" else 256)


@pytest.mark.parametrize("damage", ["owner", "limits", "repeat"])
def test_budget_cannot_be_transferred_reset_or_reused_by_another_loop(engine, damage):
    control = RequestControl("agent")
    budget = planning_budget(AgentLimits(), control)
    if damage == "owner":
        other = RequestControl("agent")
        other.planning_budget = budget
        control = other
    elif damage == "limits":
        budget.limits = AgentLimits(max_steps=1)
    else:
        planner = ScriptPlanner([action("finish", status="insufficient", context_ids=[])])
        PlannerLoop(planner).run("自编问题", engine.tool_session(), control=control)
    planner = ScriptPlanner([SEARCH])
    session = engine.tool_session()
    with pytest.raises(AgentError, match="AGENT_INVALID"):
        PlannerLoop(planner).run("自编问题", session, control=control)
    assert not planner.calls
    with pytest.raises(ToolError, match="TOOL_SESSION_CLOSED"):
        session.execute(SEARCH)


def test_shared_deadline_respects_request_end_and_reserves_strict_counts(monkeypatch):
    monkeypatch.setattr(loop.time, "monotonic", lambda: 100.0)
    control = RequestControl("agent", seconds=10)
    budget = planning_budget(AgentLimits(), control)
    assert budget.deadline == 110.0
    assert planning_budget(AgentLimits(), control) is budget
    for cost, cap in [(True, 10), (0, 10), (1, True), (11, 10), (10, 12001)]:
        with pytest.raises(AgentError):
            budget.reserve(cost, cap)
    assert budget.reserved_tokens == 0


@pytest.mark.parametrize("reason", ["QA_CANCELLED", "QA_TIMEOUT"])
def test_exhausted_allowance_still_honors_request_terminal_state(engine, reason):
    control = RequestControl("agent")
    limits = AgentLimits(max_steps=1)
    planning_budget(limits, control).begin_step()
    if reason == "QA_CANCELLED":
        control._stop.set()
    else:
        control.deadline = 0
    planner = ScriptPlanner([SEARCH])
    session = engine.tool_session()
    fallback, calls = fixed_callback(session)
    with pytest.raises(AgentError, match=reason):
        PlannerLoop(planner, limits=limits).run(
            "自编问题", session, control=control, fallback=fallback
        )
    assert not planner.calls and not calls


def fixed_callback(session):
    calls = []

    def retrieve(question):
        calls.append(question)
        # Deliberately distinct from the partly collected agent evidence.
        return dict(corpus_id=session.corpus_id, snapshot_id="fixed", catalog=[])

    return retrieve, calls


def test_fallback_update_names_the_recoverable_stop_and_nothing_else_does(engine):
    class Recording(RequestControl):
        def __init__(self):
            super().__init__("agent")
            self.updates = []

        def update(self, stage, **values):
            super().update(stage, **values)
            self.updates.append((stage, values.get("reason")))

    control, session = Recording(), engine.tool_session()
    fallback, calls = fixed_callback(session)
    result = PlannerLoop(ScriptPlanner(["invalid-json"])).run(
        "自编问题", session, control=control, fallback=fallback
    )
    assert result.mode == "fallback" and len(calls) == 1
    assert control.updates == [("agent_plan", None), ("agent_fallback", "AGENT_ACTION_INVALID")]
    for stage, reason in [("agent_plan", "AGENT_STEP_LIMIT"), ("agent_fallback", "QA_FAILED")]:
        with pytest.raises(PipelineError, match="QA_FAILED"):
            RequestControl("agent").update(stage, step=1, reason=reason)


def test_memory_revoked_after_model_counts_tokens_and_never_runs_action_or_fallback(engine):
    session = engine.tool_session()
    fallback, calls = fixed_callback(session)
    planner = ScriptPlanner([SEARCH])
    control = RequestControl("agent")

    def recheck():
        raise ConversationError("CONVERSATION_CONTEXT_UNAVAILABLE")

    control.memory = SimpleNamespace(check=recheck)
    with pytest.raises(AgentError) as failure:
        PlannerLoop(planner).run("自编问题", session, control=control, fallback=fallback)
    assert failure.value.code == "CONVERSATION_CONTEXT_UNAVAILABLE"
    assert failure.value.trace()[-1]["reserved_tokens"] == 12
    assert len(planner.calls) == 1 and not calls
    assert not any(row["stage"] == "agent_tool" for row in failure.value.trace())


def test_search_read_finish_preserves_provenance_and_detaches_state(engine, library):
    session = engine.tool_session()
    planner = ScriptPlanner([SEARCH, read_previous, finish_previous])
    fallback, calls = fixed_callback(session)
    result = PlannerLoop(planner).run("  AX-17库存规则  ", session, fallback=fallback)
    assert result.mode == "agent" and result.value()["status"] == "sufficient"
    context = result.value()["contexts"][0]
    repository = library[3]
    source = repository.get_record(context["doc_id"], context["source"]["location"])
    assert context["text"] == source["text"][context["start"] : context["end"]]
    assert context["document_revision"] == 1 and context["source"]["record_text_sha256"]
    assert len(planner.calls) == 3 and calls == []
    assert planner.calls[1]["observations"][0]["result"]["tool"] == "keyword_search"
    assert planner.calls[2]["observations"][1]["result"]["data"]["context"] == context
    assert [c["token_limit"] for c in planner.calls] == [12000, 11988, 11976]
    result.value()["contexts"][0]["text"] = "changed externally"
    result.trace().clear()
    assert result.value()["contexts"][0] == context and len(result.trace()) == 6
    encoded = json.dumps(result.trace(), ensure_ascii=False)
    assert "AX-17" not in encoded and context["text"] not in encoded and "arguments" not in encoded
    with pytest.raises(ToolError, match="TOOL_SESSION_CLOSED"):
        session.execute(SEARCH)
    assert not session._locators and not session._contexts


def test_finish_insufficient_returns_no_invented_evidence_or_extra_call(engine):
    planner = ScriptPlanner([action("finish", status="insufficient", context_ids=[])])
    result = PlannerLoop(planner).run("未提供的资料", engine.tool_session())
    assert result.value() == dict(status="insufficient", contexts=[])
    assert len(planner.calls) == 1


@pytest.mark.parametrize("planner_type", [ScriptPlanner, FinishingPlanner])
def test_first_repeat_can_finish_with_its_real_context(engine, planner_type):
    session = engine.tool_session()
    fallback, calls = fixed_callback(session)
    planner = planner_type([SEARCH, read_first, read_first, finish_previous])
    result = PlannerLoop(planner).run("自编库存", session, fallback=fallback)
    reads = [t for t in result.trace() if t.get("tool") == "read_context"]
    assert result.mode == "agent" and not calls
    assert not any(c.get("finish_only") for c in planner.calls)
    assert reads[0]["new_read_characters"] > 0 and not reads[0]["repeated_read"]
    assert reads[1]["new_read_characters"] == 0 and reads[1]["repeated_read"]
    original = planner.calls[2]["observations"][-1]["result"]["data"]["context"]
    repeated = result.value()["contexts"][0]
    assert repeated["context_id"] != original["context_id"]
    for field in ("source", "text", "start", "end", "chunk_id"):
        assert repeated[field] == original[field]


def test_two_consecutive_exact_repeats_stop_then_fall_back_once(engine):
    session = engine.tool_session()
    fallback, calls = fixed_callback(session)
    planner = ScriptPlanner([SEARCH, read_first, read_first, read_first, finish_previous])
    result = PlannerLoop(planner).run("自编库存", session, fallback=fallback)
    assert result.mode == "fallback" and len(calls) == 1 and len(planner.calls) == 4
    assert result.trace()[-1]["reason"] == "AGENT_NO_PROGRESS"
    assert result.trace()[-2]["reserved_tokens"] == 48
    assert len([t for t in result.trace() if t.get("repeated_read")]) == 2
    assert "contexts" not in result.value() and not session._contexts


@pytest.mark.parametrize("planner_type", [ScriptPlanner, FinishingPlanner])
def test_first_covered_narrowing_is_useful_and_does_not_stop(engine, planner_type):
    def narrow(observations):
        return read_first(observations) | {
            "arguments": read_first(observations)["arguments"] | dict(start=3, max_chars=5)
        }

    planner = planner_type([SEARCH, read_first, narrow, narrow, finish_previous])
    result = PlannerLoop(planner).run("自编库存", engine.tool_session())
    reads = [t for t in result.trace() if t.get("tool") == "read_context"]
    assert result.mode == "agent" and reads[1]["new_read_characters"] == 0
    assert not reads[1]["repeated_read"] and reads[2]["repeated_read"]
    context = result.value()["contexts"][0]
    assert context["start"] == 3 and context["end"] == 8
    assert not any(c.get("finish_only") for c in planner.calls)


def test_navigation_between_repeats_gets_original_step_budget(engine):
    planner = ScriptPlanner([SEARCH, read_first, read_first, SEARCH, read_first, finish_previous])
    result = PlannerLoop(planner).run("自编库存", engine.tool_session())
    assert result.mode == "agent" and len(planner.calls) == 6
    assert len([t for t in result.trace() if t.get("repeated_read")]) == 2


def test_capable_planner_can_navigate_after_first_repeat_with_a_different_locator(engine):
    def narrow(observations):
        return read_first(observations) | {
            "arguments": read_first(observations)["arguments"] | dict(start=3, max_chars=5)
        }

    planner = FinishingPlanner([SEARCH, read_first, SEARCH, read_previous, narrow, finish_previous])
    result = PlannerLoop(planner).run("自编库存", engine.tool_session())
    assert result.mode == "agent" and len(planner.calls) == 6
    assert not any(c.get("finish_only") for c in planner.calls)
    first, second, _ = [
        o for o in planner.calls[-1]["observations"] if o["action"]["tool"] == "read_context"
    ]
    assert first["action"]["arguments"]["ref_id"] != second["action"]["arguments"]["ref_id"]
    assert len([t for t in result.trace() if t.get("repeated_read")]) == 1
    assert result.value()["contexts"][0]["start"] == 3
    assert result.value()["contexts"][0]["end"] == 8


@pytest.mark.parametrize("change", ["cancel", "revoke"])
@pytest.mark.parametrize("planner_type", [ScriptPlanner, FinishingPlanner])
def test_guard_after_repeat_wins_over_no_progress_fallback(
    engine, library, monkeypatch, change, planner_type
):
    session = engine.tool_session()
    fallback, calls = fixed_callback(session)
    stopped = threading.Event()
    execute = session.execute
    reads = 0

    def changing(value):
        nonlocal reads
        result = execute(value)
        if value["tool"] == "read_context":
            reads += 1
            if reads == 3:
                if change == "cancel":
                    stopped.set()
                else:
                    with Catalog(library[0].data_dir) as catalog:
                        catalog._connection.execute(
                            "UPDATE documents SET deleted=1 WHERE doc_id=?",
                            (library[3].records()[0]["doc_id"],),
                        )
                        catalog._connection.commit()
        return result

    monkeypatch.setattr(session, "execute", changing)
    planner = planner_type([SEARCH, read_first, read_first, read_first])
    with pytest.raises(
        AgentError, match="AGENT_CANCELLED" if change == "cancel" else "LIBRARY_CORPUS_CHANGED"
    ):
        PlannerLoop(planner).run("自编库存", session, fallback=fallback, cancelled=stopped.is_set)
    assert not calls and not session._contexts
    assert not any(c.get("finish_only") for c in planner.calls)


def test_partial_context_is_discarded_when_real_fixed_retrieval_takes_over(engine):
    session = engine.tool_session()
    planner = ScriptPlanner([SEARCH, read_previous, "invalid"])
    calls = []

    def fallback(question):
        calls.append(question)
        result = engine.retrieve(question, 5, strategy="dense")
        return dict(
            corpus_id=session.corpus_id,
            snapshot_id=result.snapshot_id,
            catalog=result.catalog(),
            evidence=[asdict(e) for e in result.evidence],
        )

    result = PlannerLoop(planner).run("AX-17库存", session, fallback=fallback)
    assert result.mode == "fallback" and len(calls) == 1 and result.value()["catalog"]
    assert "contexts" not in result.value()
    assert planner.calls[2]["observations"][-1]["result"]["data"]["context"]["text"]
    assert not session._locators and not session._contexts


@pytest.mark.parametrize("max_tokens,mode,calls", [(36, "agent", 3), (35, "fallback", 2)])
def test_finish_respects_exact_cumulative_token_limit(engine, max_tokens, mode, calls):
    session = engine.tool_session()
    fallback, _ = fixed_callback(session)
    result = PlannerLoop(
        ScriptPlanner([SEARCH, read_previous, finish_previous]),
        limits=AgentLimits(max_tokens=max_tokens),
    ).run("AX-17库存", session, fallback=fallback)
    assert result.mode == mode and session._calls == calls


@pytest.mark.parametrize("change", ["cancel", "time", "revoke"])
@pytest.mark.parametrize("capable", [False, True])
def test_final_finish_result_is_rechecked_before_publication(
    engine, library, monkeypatch, change, capable
):
    clock = [100.0]
    monkeypatch.setattr(loop.time, "monotonic", lambda: clock[0])
    stopped = threading.Event()
    session = engine.tool_session()
    execute = session.execute
    fallback, calls = fixed_callback(session)

    def finishing(value):
        result = execute(value)
        if value["tool"] == "finish":
            if change == "cancel":
                stopped.set()
            elif change == "time":
                clock[0] += 2
            else:
                with Catalog(library[0].data_dir) as catalog:
                    catalog._connection.execute(
                        "UPDATE documents SET deleted=1 WHERE doc_id=?",
                        (library[3].records()[0]["doc_id"],),
                    )
                    catalog._connection.commit()
        return result

    monkeypatch.setattr(session, "execute", finishing)
    planner = (FinishingPlanner if capable else ScriptPlanner)(
        [SEARCH, read_previous, finish_previous]
    )
    limits = dict(max_steps=3) if capable else {}
    if change == "time":
        result = PlannerLoop(planner, limits=AgentLimits(seconds=1, **limits)).run(
            "AX-17库存", session, fallback=fallback, cancelled=stopped.is_set
        )
        assert result.mode == "fallback" and "contexts" not in result.value() and len(calls) == 1
    else:
        with pytest.raises(
            AgentError, match="AGENT_CANCELLED" if change == "cancel" else "LIBRARY_CORPUS_CHANGED"
        ):
            PlannerLoop(planner, limits=AgentLimits(**limits)).run(
                "AX-17库存", session, fallback=fallback, cancelled=stopped.is_set
            )
        assert calls == []


@pytest.mark.parametrize(
    "bad",
    [
        "not json",
        "[]",
        "{}",
        '{"tool":"keyword_search","tool":"finish","arguments":{}}',
        '{"tool":"vector_search","arguments":{"query":"test","top_k":NaN}}',
        action("delete_document", path="C:/synthetic"),
        action("vector_search", query="库存", top_k=True),
        {**SEARCH, "thought": "unrequested"},
        action("finish", status="sufficient", context_ids=[]),
        action("read_context", ref_id="L" + "a" * 32 + "_1"),
    ],
)
def test_invalid_or_unknown_actions_fall_back_once_without_mixing_evidence(engine, bad):
    session = engine.tool_session()
    fallback, calls = fixed_callback(session)
    planner = ScriptPlanner([bad])
    result = PlannerLoop(planner).run("自编问题", session, fallback=fallback)
    assert result.mode == "fallback" and len(calls) == len(planner.calls) == 1
    assert result.value()["catalog"] == [] and "contexts" not in result.value()
    assert result.trace()[-1]["stage"] == "agent_fallback"
    assert not session._locators and not session._contexts


@pytest.mark.parametrize(
    "response",
    [
        {},
        {"choices": []},
        {"choices": [{}, {}]},
        {"choices": [dict(finish_reason="length", message=dict(content=json.dumps(SEARCH)))]},
        {"choices": [dict(finish_reason="stop", message=dict(content=None))]},
    ],
)
def test_invalid_completion_contract_never_executes_tools(engine, monkeypatch, response):
    planner = ScriptPlanner([])
    monkeypatch.setattr(
        planner, "plan", lambda *a, **kw: (response, dict(input_tokens=4, output_budget=8))
    )
    session = engine.tool_session()
    monkeypatch.setattr(session, "execute", lambda *_: pytest.fail("Malformed output executed"))
    with pytest.raises(AgentError, match="AGENT_ACTION_INVALID"):
        PlannerLoop(planner).run("自编问题", session)


@pytest.mark.parametrize(
    "metadata",
    [
        {},
        dict(input_tokens=True, output_budget=8),
        dict(input_tokens=0, output_budget=8),
        dict(input_tokens=4, output_budget=-1),
        dict(input_tokens=4, output_budget=257),
    ],
)
def test_missing_or_invalid_counts_are_terminal(engine, metadata):
    session = engine.tool_session()
    fallback, calls = fixed_callback(session)
    with pytest.raises(AgentError, match="AGENT_METADATA_INVALID"):
        PlannerLoop(ScriptPlanner([SEARCH], metadata=metadata)).run(
            "自编问题", session, fallback=fallback
        )
    assert calls == [] and session._calls == 0


@pytest.mark.parametrize(
    "limits,expected,model_calls,tool_calls",
    [
        (AgentLimits(max_steps=1), "AGENT_STEP_LIMIT", 1, 1),
        (AgentLimits(max_tokens=24), "AGENT_TOKEN_LIMIT", 2, 2),
        (AgentLimits(max_tokens=23), "AGENT_TOKEN_LIMIT", 2, 1),
        (AgentLimits(max_history_bytes=100), "AGENT_HISTORY_LIMIT", 1, 1),
    ],
)
def test_limits_stop_planning_and_invoke_fixed_retrieval_once(
    engine, limits, expected, model_calls, tool_calls
):
    session = engine.tool_session()
    planner = ScriptPlanner([SEARCH] * 8)
    fallback, calls = fixed_callback(session)
    result = PlannerLoop(planner, limits=limits).run("自编问题", session, fallback=fallback)
    assert result.mode == "fallback" and result.trace()[-1]["reason"] == expected
    assert len(planner.calls) == model_calls and session._calls == tool_calls and len(calls) == 1


@pytest.mark.parametrize("at", ["before", "planning", "tool"])
def test_cancellation_does_not_fall_back_or_publish_selected_content(engine, monkeypatch, at):
    stopped = threading.Event()
    session = engine.tool_session()
    fallback, calls = fixed_callback(session)

    def planning(_):
        if at == "planning":
            stopped.set()
        return SEARCH

    planner = ScriptPlanner([planning])
    if at == "before":
        stopped.set()
    execute = session.execute

    def read_and_cancel(value):
        result = execute(value)
        stopped.set()
        return result

    if at == "tool":
        monkeypatch.setattr(session, "execute", read_and_cancel)
    with pytest.raises(AgentError, match="AGENT_CANCELLED"):
        PlannerLoop(planner).run("自编问题", session, fallback=fallback, cancelled=stopped.is_set)
    assert not calls and not session._contexts


@pytest.mark.parametrize("at", ["planning", "tool"])
def test_expired_call_result_is_discarded_before_fallback(engine, monkeypatch, at):
    clock = [100.0]
    monkeypatch.setattr(loop.time, "monotonic", lambda: clock[0])
    session = engine.tool_session()
    fallback, calls = fixed_callback(session)

    def planning(_):
        if at == "planning":
            clock[0] += 2
        return SEARCH

    execute = session.execute

    def delayed_tool(value):
        result = execute(value)
        clock[0] += 2
        return result

    if at == "tool":
        monkeypatch.setattr(session, "execute", delayed_tool)
    planner = ScriptPlanner([planning])
    result = PlannerLoop(planner, limits=AgentLimits(seconds=1)).run(
        "自编问题", session, fallback=fallback
    )
    assert result.mode == "fallback" and result.trace()[-1]["reason"] == "AGENT_TIME_LIMIT"
    assert len(calls) == 1 and len(planner.calls) == 1
    assert session._calls == (0 if at == "planning" else 1)


def ends_late(clock, error, *, then=None):
    """A call still running when the planner's deadline passes, ending with ``error``."""

    def call(*_, **__):
        clock[0] += 2
        if then is not None:
            then()
        raise error

    return call


@pytest.mark.parametrize(
    ("at", "code"),
    [("planning", "LLM_TIMEOUT"), ("tool", "RETRIEVAL_TIMEOUT"), ("check", "RETRIEVAL_TIMEOUT")],
)
def test_planner_time_running_out_inside_a_call_falls_back_without_retry(
    engine, monkeypatch, at, code
):
    """#22 rule B: the planner's own deadline inside a call is AGENT_TIME_LIMIT, not terminal."""
    clock = [100.0]
    monkeypatch.setattr(loop.time, "monotonic", lambda: clock[0])
    session = engine.tool_session()
    fallback, calls = fixed_callback(session)
    if at == "planning":  # The gateway gives up at the planner's deadline.
        planner = ScriptPlanner([ends_late(clock, GatewayError(code))])
    else:
        planner = ScriptPlanner([SEARCH])
    if at == "tool":  # The session's check after the read finds the deadline passed.
        monkeypatch.setattr(session, "execute", ends_late(clock, RetrievalFailure(code)))
    if at == "check":  # Between the loop's own time check and the session's (the race).
        check, raced = session.check_current, []

        def racing():
            if not raced:
                raced.append(True)
                ends_late(clock, RetrievalFailure(code))()
            return check()

        monkeypatch.setattr(session, "check_current", racing)
    result = PlannerLoop(planner, limits=AgentLimits(seconds=1)).run(
        "自编问题", session, fallback=fallback, control=RequestControl("agent")
    )
    assert result.mode == "fallback" and result.trace()[-1]["reason"] == "AGENT_TIME_LIMIT"
    stop = next(row for row in result.trace() if row["stage"] == "agent_stop")
    assert (stop["error_code"], stop["interrupted_code"]) == ("AGENT_TIME_LIMIT", code)
    assert len(calls) == 1 and len(planner.calls) == (0 if at == "check" else 1)


@pytest.mark.parametrize("case", ["cancel", "request deadline", "version change"])
def test_planner_time_out_inside_a_call_stays_terminal_when_the_request_is_over(
    engine, monkeypatch, case
):
    clock = [100.0]
    monkeypatch.setattr(loop.time, "monotonic", lambda: clock[0])
    session = engine.tool_session()
    fallback, calls = fixed_callback(session)
    # The request's own deadline is the binding one when it comes before the planner's.
    control = RequestControl("agent", seconds=1 if case == "request deadline" else 600)
    limits = AgentLimits(seconds=120 if case == "request deadline" else 1)
    if case == "version change":
        planner, expected = ScriptPlanner([SEARCH]), "LIBRARY_CORPUS_CHANGED"
        late = ends_late(clock, LibraryQueryError(expected))
        monkeypatch.setattr(session, "execute", late)
    else:
        then = control.cancel if case == "cancel" else None
        planner = ScriptPlanner([ends_late(clock, GatewayError("LLM_TIMEOUT"), then=then)])
        expected = "LLM_TIMEOUT"
    with pytest.raises(AgentError, match=expected) as info:
        PlannerLoop(planner, limits=limits).run(
            "自编问题", session, fallback=fallback, control=control
        )
    assert calls == [] and len(planner.calls) == 1
    stop = next(row for row in info.value.trace() if row["stage"] == "agent_stop")
    assert stop["error_code"] == expected and "interrupted_code" not in stop


@pytest.mark.parametrize("change", ["revoke", "update"])
def test_change_while_planning_is_terminal_before_tool_or_fallback(engine, library, change):
    settings, embedding, _, repository = library
    session = engine.tool_session()
    fallback, calls = fixed_callback(session)

    def planning(_):
        if change == "revoke":
            with Catalog(settings.data_dir) as catalog:
                catalog._connection.execute(
                    "UPDATE documents SET deleted=1 WHERE doc_id=?",
                    (repository.records()[0]["doc_id"],),
                )
                catalog._connection.commit()
        else:
            publish_next(settings, embedding)
        return SEARCH

    with pytest.raises(AgentError, match="LIBRARY_CORPUS_CHANGED"):
        PlannerLoop(ScriptPlanner([planning])).run("自编问题", session, fallback=fallback)
    assert calls == [] and session._calls == 0


@pytest.mark.parametrize("code", ["LLM_TIMEOUT", "LLM_CONNECTION_FAILED", "TOOL_SESSION_CLOSED"])
def test_uncertain_transport_or_closed_session_never_retries_or_falls_back(engine, code):
    session = engine.tool_session()
    fallback, calls = fixed_callback(session)
    error = GatewayError(code) if code.startswith("LLM_") else ToolError(code)
    planner = ScriptPlanner([error])
    with pytest.raises(AgentError, match=code):
        PlannerLoop(planner).run("自编问题", session, fallback=fallback)
    assert len(planner.calls) == 1 and calls == []


def test_revocation_during_fallback_blocks_its_result(engine, library):
    session = engine.tool_session()
    calls = []

    def fallback(_):
        calls.append(True)
        with Catalog(library[0].data_dir) as catalog:
            catalog._connection.execute(
                "UPDATE documents SET deleted=1 WHERE doc_id=?",
                (library[3].records()[0]["doc_id"],),
            )
            catalog._connection.commit()
        return dict(corpus_id=session.corpus_id, catalog=[])

    with pytest.raises(AgentError, match="LIBRARY_CORPUS_CHANGED"):
        PlannerLoop(ScriptPlanner(["invalid"])).run("自编问题", session, fallback=fallback)
    assert len(calls) == 1


def test_fallback_failure_is_not_retried_and_is_sanitized(engine):
    calls = []

    def fallback(_):
        calls.append(True)
        raise RuntimeError("private raw error")

    with pytest.raises(AgentError, match="AGENT_FALLBACK_FAILED") as caught:
        PlannerLoop(ScriptPlanner(["invalid"])).run(
            "自编问题", engine.tool_session(), fallback=fallback
        )
    assert len(calls) == 1 and "private" not in json.dumps(caught.value.trace())


@pytest.mark.parametrize("kind", ["wrong_corpus", "non_dict", "large", "nan", "cancel"])
def test_fallback_protocol_and_cancellation_block_result(engine, kind):
    session = engine.tool_session()
    calls, stopped = [], threading.Event()

    def fallback(_):
        calls.append(True)
        if kind == "wrong_corpus":
            return dict(corpus_id="other")
        if kind == "non_dict":
            return []
        if kind == "cancel":
            stopped.set()
        return dict(
            corpus_id=session.corpus_id,
            data=("x" * 512 * 1024 if kind == "large" else float("nan") if kind == "nan" else []),
        )

    with pytest.raises(
        AgentError, match="AGENT_CANCELLED" if kind == "cancel" else "AGENT_FALLBACK_FAILED"
    ):
        PlannerLoop(ScriptPlanner(["invalid"])).run(
            "自编问题", session, fallback=fallback, cancelled=stopped.is_set
        )
    assert len(calls) == 1


def test_restricted_visibility_session_cannot_fall_back_to_unfiltered_retrieval(engine):
    session = engine.tool_session(permitted_document=lambda _: False)
    fallback, calls = fixed_callback(session)
    planner = ScriptPlanner([SEARCH, "invalid"])
    with pytest.raises(AgentError, match="LIBRARY_ACCESS_BLOCKED"):
        PlannerLoop(planner).run("自编问题", session, fallback=fallback)
    assert not calls and not planner.calls[1]["observations"][0]["result"]["data"]["hits"]


@pytest.mark.parametrize("at", ["before", "planning", "fallback"])
def test_explicitly_closed_session_blocks_planning_and_fallback_result(engine, at):
    session = engine.tool_session()
    calls = []

    def planning(_):
        if at == "planning":
            session.close()
        return "invalid"

    def fallback(_):
        calls.append(True)
        session.close()
        return dict(corpus_id=session.corpus_id, catalog=[])

    if at == "before":
        session.close()
    planner = ScriptPlanner([planning])
    with pytest.raises(AgentError, match="TOOL_SESSION_CLOSED"):
        PlannerLoop(planner).run("自编问题", session, fallback=fallback)
    assert len(calls) == (1 if at == "fallback" else 0)
    assert len(planner.calls) == (0 if at == "before" else 1)


@pytest.mark.parametrize(
    "values",
    [
        dict(max_steps=True),
        dict(max_tokens=0),
        dict(output_tokens=1025),
        dict(seconds=True),
        dict(seconds=float("nan")),
        dict(seconds=10**400),
        dict(max_history_bytes=-1),
    ],
)
def test_limits_require_finite_strict_values(values):
    with pytest.raises(AgentError, match="AGENT_INVALID"):
        AgentLimits(**values)


@pytest.mark.parametrize("reserve", [True, -1, 256 * 1024 + 1])
def test_finish_reserve_is_strict_and_bounded(reserve):
    with pytest.raises(AgentError, match="AGENT_INVALID"):
        AgentLimits(finish_reserve_tokens=reserve)


def test_last_step_is_reserved_for_finish_inside_original_limits(engine):
    planner = FinishingPlanner([SEARCH, read_first, finish_previous])
    result = PlannerLoop(planner, limits=AgentLimits(max_steps=3)).run(
        "自编库存", engine.tool_session()
    )
    assert result.mode == "agent" and len(planner.calls) == 3
    assert [c["token_limit"] for c in planner.calls] == [10976, 10964, 11976]
    assert [c.get("finish_only", False) for c in planner.calls] == [False, False, True]
    end = [t for t in result.trace() if t.get("phase") == "finish"]
    assert end[0]["step"] == 3 and end[0]["reason"] == "AGENT_STEP_LIMIT"


def test_zero_reserve_preserves_original_planning_contract(engine):
    planner = FinishingPlanner([SEARCH, read_first, finish_previous])
    result = PlannerLoop(planner, limits=AgentLimits(finish_reserve_tokens=0)).run(
        "自编库存", engine.tool_session()
    )
    assert result.mode == "agent" and not any(c.get("finish_only") for c in planner.calls)
    assert planner.calls[0]["token_limit"] == 12000


@pytest.mark.parametrize("code", ["LLM_TOKEN_BUDGET_EXCEEDED", "LLM_CONTEXT_EXCEEDED"])
def test_known_preflight_refusal_gets_one_distinct_finish_with_remaining_budget(engine, code):
    planner = FinishingPlanner([SEARCH, read_first, GatewayError(code), finish_previous])
    result = PlannerLoop(planner).run("自编库存", engine.tool_session())
    assert result.mode == "agent" and len(planner.calls) == 4
    assert planner.calls[-1]["finish_only"] and planner.calls[-1]["token_limit"] == 11976
    assert planner.calls[-1]["deadline"] == planner.calls[0]["deadline"]
    refusal = [t for t in result.trace() if t.get("error_code") == code]
    assert refusal[0]["step"] == 3 and refusal[0]["stage"] == "agent_plan"
    assert [t for t in result.trace() if t.get("phase") == "finish"][0]["reason"] == code


def test_remaining_budget_triggers_finish_without_spending_reserved_share(engine):
    planner = FinishingPlanner([SEARCH, read_first, finish_previous])
    result = PlannerLoop(planner, limits=AgentLimits(max_tokens=36, finish_reserve_tokens=12)).run(
        "自编库存", engine.tool_session()
    )
    assert result.mode == "agent"
    assert [c["token_limit"] for c in planner.calls] == [24, 12, 12]
    assert planner.calls[-1]["finish_only"]
    assert [t for t in result.trace() if t.get("phase") == "finish"][0][
        "reason"
    ] == "AGENT_TOKEN_LIMIT"


def test_two_repeats_get_only_one_finish_and_keep_real_context(engine):
    planner = FinishingPlanner([SEARCH, read_first, read_first, read_first, finish_previous])
    result = PlannerLoop(planner).run("自编库存", engine.tool_session())
    assert result.mode == "agent" and len(planner.calls) == 5
    assert planner.calls[-1]["finish_only"]
    assert [c["token_limit"] for c in planner.calls] == [10976, 10964, 10952, 10940, 11952]
    assert len([t for t in result.trace() if t.get("repeated_read")]) == 2
    assert [t for t in result.trace() if t.get("phase") == "finish"][0][
        "reason"
    ] == "AGENT_NO_PROGRESS"
    assert result.value()["contexts"] == [
        planner.calls[-1]["observations"][-1]["result"]["data"]["context"]
    ]


def test_repeat_stop_is_not_sufficiency_and_can_fall_back_once(engine):
    session = engine.tool_session()
    fallback, calls = fixed_callback(session)
    planner = FinishingPlanner(
        [
            SEARCH,
            read_first,
            read_first,
            read_first,
            action("finish", status="insufficient", context_ids=[]),
        ]
    )
    result = PlannerLoop(planner).run("缺少另一项依据", session, fallback=fallback)
    assert result.mode == "fallback" and len(calls) == 1 and len(planner.calls) == 5
    assert planner.calls[-1]["finish_only"]
    assert result.trace()[-1]["reason"] == "AGENT_FINISH_INSUFFICIENT"
    assert result.trace()[-2]["reserved_tokens"] == 60
    assert "contexts" not in result.value() and not session._contexts


@pytest.mark.parametrize("forced", [False, True])
def test_lookup_incomplete_uses_one_fallback_in_either_planning_phase(engine, forced):
    session = engine.tool_session()
    fallback, calls = fixed_callback(session)
    planner = FinishingPlanner(
        [
            SEARCH,
            read_first,
            action("finish", status="insufficient", decision="lookup_incomplete", context_ids=[]),
        ]
    )
    result = PlannerLoop(planner, limits=AgentLimits(max_steps=3 if forced else 8)).run(
        "已有仓位，但还缺联系人依据", session, fallback=fallback
    )
    assert result.mode == "fallback" and len(calls) == 1 and len(planner.calls) == 3
    assert bool(planner.calls[-1].get("finish_only")) == forced
    assert result.trace()[-1]["reason"] == "AGENT_LOOKUP_INCOMPLETE"
    assert result.trace()[-2]["reserved_tokens"] == 36
    assert result.trace()[-3]["finish_decision"] == "lookup_incomplete"
    assert "contexts" not in result.value() and not session._contexts
    assert "联系人" not in json.dumps(result.trace(), ensure_ascii=False)


@pytest.mark.parametrize("change", ["cancel", "revoke"])
def test_guard_after_new_incomplete_finish_wins_before_fallback(
    engine, library, monkeypatch, change
):
    session = engine.tool_session()
    fallback, calls = fixed_callback(session)
    stopped = threading.Event()
    execute = session.execute

    def changing(value):
        result = execute(value)
        if value["tool"] == "finish":
            if change == "cancel":
                stopped.set()
            else:
                with Catalog(library[0].data_dir) as catalog:
                    catalog._connection.execute(
                        "UPDATE documents SET deleted=1 WHERE doc_id=?",
                        (library[3].records()[0]["doc_id"],),
                    )
                    catalog._connection.commit()
        return result

    monkeypatch.setattr(session, "execute", changing)
    planner = FinishingPlanner(
        [
            SEARCH,
            read_first,
            action("finish", status="insufficient", decision="lookup_incomplete", context_ids=[]),
        ]
    )
    with pytest.raises(
        AgentError, match="AGENT_CANCELLED" if change == "cancel" else "LIBRARY_CORPUS_CHANGED"
    ):
        PlannerLoop(planner).run("自编问题", session, fallback=fallback, cancelled=stopped.is_set)
    assert not calls and not session._contexts


def test_zero_reserve_keeps_two_repeat_threshold(engine):
    session = engine.tool_session()
    fallback, calls = fixed_callback(session)
    planner = FinishingPlanner([SEARCH, read_first, read_first, read_first])
    result = PlannerLoop(planner, limits=AgentLimits(finish_reserve_tokens=0)).run(
        "自编库存", session, fallback=fallback
    )
    assert result.mode == "fallback" and len(calls) == 1 and len(planner.calls) == 4
    assert result.trace()[-1]["reason"] == "AGENT_NO_PROGRESS"
    assert not any(c.get("finish_only") for c in planner.calls)


@pytest.mark.parametrize(
    "final,expected",
    [
        (SEARCH, "AGENT_ACTION_INVALID"),
        (action("finish", status="insufficient", context_ids=[]), "AGENT_FINISH_INSUFFICIENT"),
        (GatewayError("LLM_TOKEN_BUDGET_EXCEEDED"), "LLM_TOKEN_BUDGET_EXCEEDED"),
        (GatewayError("LLM_CONTEXT_EXCEEDED"), "LLM_CONTEXT_EXCEEDED"),
    ],
)
def test_finish_failure_uses_one_fixed_fallback_no_second_finish(engine, final, expected):
    session = engine.tool_session()
    fallback, calls = fixed_callback(session)
    planner = FinishingPlanner([SEARCH, read_first, final])
    result = PlannerLoop(planner, limits=AgentLimits(max_steps=3)).run(
        "自编库存", session, fallback=fallback
    )
    assert result.mode == "fallback" and len(calls) == 1 and len(planner.calls) == 3
    assert planner.calls[-1]["finish_only"] or isinstance(final, Exception)
    assert result.trace()[-1]["reason"] == expected and "contexts" not in result.value()
    assert session._calls == (3 if expected == "AGENT_FINISH_INSUFFICIENT" else 2)


@pytest.mark.parametrize(
    "code", ["LLM_TIMEOUT", "LLM_CONNECTION_FAILED", "LLM_HTTP_ERROR", "LLM_RESPONSE_INVALID"]
)
def test_uncertain_ordinary_or_finish_calls_never_try_more_model_requests(engine, code):
    for at_finish in (False, True):
        session = engine.tool_session()
        fallback, calls = fixed_callback(session)
        planner = FinishingPlanner([SEARCH, read_first, GatewayError(code)])
        with pytest.raises(AgentError, match=code):
            PlannerLoop(planner, limits=AgentLimits(max_steps=3 if at_finish else 8)).run(
                "自编库存", session, fallback=fallback
            )
        assert len(planner.calls) == 3 and not calls


def test_navigation_cannot_spend_reserved_tokens_with_dishonest_metadata(engine):
    session = engine.tool_session()
    planner = FinishingPlanner([SEARCH], metadata=dict(input_tokens=10, output_budget=8))
    with pytest.raises(AgentError, match="AGENT_TOKEN_LIMIT"):
        PlannerLoop(planner, limits=AgentLimits(max_tokens=25, finish_reserve_tokens=12)).run(
            "自编库存", session
        )
    assert session._calls == 0 and len(planner.calls) == 1


@pytest.mark.parametrize("change", ["cancel", "revoke"])
def test_guard_after_refused_preflight_wins_before_finish(engine, library, change):
    session = engine.tool_session()
    fallback, calls = fixed_callback(session)
    stopped = threading.Event()

    def refusing(_):
        if change == "cancel":
            stopped.set()
        else:
            with Catalog(library[0].data_dir) as catalog:
                catalog._connection.execute(
                    "UPDATE documents SET deleted=1 WHERE doc_id=?",
                    (library[3].records()[0]["doc_id"],),
                )
                catalog._connection.commit()
        raise GatewayError("LLM_TOKEN_BUDGET_EXCEEDED")

    planner = FinishingPlanner([SEARCH, read_first, refusing, finish_previous])
    with pytest.raises(
        AgentError, match="AGENT_CANCELLED" if change == "cancel" else "LIBRARY_CORPUS_CHANGED"
    ):
        PlannerLoop(planner).run("自编库存", session, fallback=fallback, cancelled=stopped.is_set)
    assert len(planner.calls) == 3 and not calls and not session._contexts


class BatchPlanner(FinishingPlanner):
    """A native planner's restored reply: a JSON list for several calls (#40)."""

    parallel_calls = 4


def test_a_native_round_runs_its_calls_in_order_as_one_step(engine):
    second = action("keyword_search", query="AX-17")
    planner = BatchPlanner([[SEARCH, second], read_previous, finish_previous])
    result = PlannerLoop(planner).run("自编库存", engine.tool_session())
    assert result.mode == "agent"
    process = result.process()
    assert [(row["step"], row["action"]["tool"]) for row in process] == [
        (1, "keyword_search"),
        (1, "keyword_search"),
        (2, "read_context"),
        (3, "finish"),
    ]
    assert [row["action"]["arguments"]["query"] for row in process[:2]] == ["AX-17 库存", "AX-17"]
    plans = [row for row in result.trace() if row["stage"] == "agent_plan"]
    assert [row["step"] for row in plans] == [1, 2, 3]
    assert plans[0]["calls"] == 2 and all("calls" not in row for row in plans[1:])
    # The next round sees both results, in reply order.
    assert [o["action"]["arguments"]["query"] for o in planner.calls[1]["observations"]] == [
        "AX-17 库存",
        "AX-17",
    ]


@pytest.mark.parametrize("case", ["json_planner", "too_many", "with_finish", "finish_phase"])
def test_batches_outside_a_native_round_never_run(engine, case):
    finish = action("finish", status="insufficient", context_ids=[])
    planner_type, script = BatchPlanner, [[SEARCH, SEARCH]]
    if case == "json_planner":
        planner_type = FinishingPlanner
    elif case == "too_many":
        script = [[SEARCH] * 5]
    elif case == "with_finish":
        script = [[SEARCH, finish]]
    else:
        script = [SEARCH, [finish, finish]]
    planner = planner_type(script)
    session = engine.tool_session()
    limits = AgentLimits(max_steps=2) if case == "finish_phase" else AgentLimits()
    with pytest.raises(AgentError, match="^AGENT_ACTION_INVALID$") as caught:
        PlannerLoop(planner, limits=limits).run("自编库存", session)
    ran = [row["action"]["tool"] for row in caught.value.process()]
    assert ran == (["keyword_search"] if case == "finish_phase" else [])
