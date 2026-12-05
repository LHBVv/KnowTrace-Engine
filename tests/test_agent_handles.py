"""Short model handles over real read-only sessions; no semantic assumptions."""

import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_agent_runtime import pipe as pipe_fixture
from test_agent_tools import engine as engine_fixture
from test_library_qa import library as library_fixture
from test_llm_gateway import settings

from kb_agent.agents.handles import PlannerHandles, handle_schema
from kb_agent.agents.loop import AgentError, PlannerLoop, _action
from kb_agent.agents.planner import LocalPlanner, finishing_view, planning_schema, planning_view
from kb_agent.agents.tools import FinishAction, ToolError, action_schema

engine, library = engine_fixture, library_fixture
pipe = pipe_fixture


def reply(tool, **arguments):
    return dict(
        choices=[
            dict(
                finish_reason="stop",
                message=dict(
                    content=json.dumps(dict(tool=tool, arguments=arguments), ensure_ascii=False)
                ),
            )
        ]
    )


def observe(session, history, tool, **arguments):
    action = dict(tool=tool, arguments=arguments)
    result = session.execute(action)
    history.append(dict(action=action, result=result))
    return result["data"]


def test_aliases_are_append_stable_and_finish_uses_the_same_full_history(engine):
    session, history = engine.tool_session(), []
    try:
        hit = observe(session, history, "keyword_search", query="AX-17 库存")["hits"][0]
        prefixes = [PlannerHandles(history).project(planning_view(history))]
        context = observe(session, history, "read_context", ref_id=hit["ref_id"])["context"]
        prefixes.append(PlannerHandles(history).project(planning_view(history)))
        observe(session, history, "keyword_search", query="AX-17 库存")
        duplicate = observe(session, history, "read_context", ref_id=hit["ref_id"])["context"]
        before = deepcopy(history)
        handles = PlannerHandles(history)
        view = handles.project(planning_view(history))
        assert all(view[: len(prefix)] == prefix for prefix in prefixes)
        assert view[0]["data"]["hits"][0]["ref_id"] == "L1"
        assert view[0]["data"]["hits"][0]["doc_id"] == "D1"
        assert view[1]["data"]["context"]["context_id"] == "C1"
        assert view[3]["data"]["context"]["context_id"] == "C2"
        assert view[3]["data"]["context"]["text_context_id"] == "C1"
        finished = handles.project(finishing_view(history))
        assert finished[0]["context"]["context_id"] == "C1"
        assert finished[-1]["context"]["text_context_id"] == "C1"
        assert finished[-1]["context"]["context_id"] == "C2"
        assert history == before
        assert len(json.dumps(view)) < len(json.dumps(planning_view(history)))
        planner = LocalPlanner(settings())
        original = reply("finish", decision="answer_ready", context_ids=["C2"])
        frozen = deepcopy(original)
        canonical = _action(planner.restore_response(original, history))
        result = session.execute(canonical)
        assert result["data"]["contexts"] == [duplicate]
        assert context["context_id"] != duplicate["context_id"]
        assert original == frozen
    finally:
        session.close()


def test_only_protocol_fields_are_rewritten_not_source_text_or_query(engine):
    session, history = engine.tool_session(), []
    try:
        hit = observe(session, history, "keyword_search", query="AX-17 库存")["hits"][0]
        observe(session, history, "read_context", ref_id=hit["ref_id"])
        # These strings are data, even when they look exactly like handles.
        sentinel = f'{hit["doc_id"]} {hit["ref_id"]} C1 L1 D1 {{"ref_id":"L1"}}'
        history[0]["action"]["arguments"]["query"] = sentinel
        history[0]["result"]["data"]["hits"][0]["preview"] = sentinel
        raw = history[-1]["result"]["data"]
        raw["context"]["text"] = raw["context_prefix"] = sentinel
        raw["context"]["source"]["source"] = sentinel
        raw["context"]["source"]["location"] = sentinel
        view = PlannerHandles(history).project(planning_view(history))
        assert view[0]["action"]["arguments"]["query"] == sentinel
        assert view[0]["data"]["hits"][0]["preview"] == sentinel
        assert view[-1]["data"]["context"]["text"] == sentinel
        assert view[-1]["data"]["context_prefix"] == sentinel
        assert view[-1]["data"]["source"] == dict(source=sentinel, location=sentinel)
        assert (
            _action(
                LocalPlanner(settings()).restore_response(
                    reply("keyword_search", query=sentinel), history
                )
            )["arguments"]["query"]
            == sentinel
        )
    finally:
        session.close()


@pytest.mark.parametrize("identifier", ["L99", "C1", "D1", "L0", "L01", 1, None, []])
def test_unissued_or_wrong_kind_handles_are_rejected(engine, identifier):
    session, history = engine.tool_session(), []
    try:
        observe(session, history, "keyword_search", query="AX-17 库存")
        with pytest.raises(AgentError, match="AGENT_ACTION_INVALID"):
            LocalPlanner(settings()).restore_response(
                reply("read_context", ref_id=identifier), history
            )
    finally:
        session.close()


def test_canonical_bypass_and_previous_request_are_not_accepted(engine):
    session, history = engine.tool_session(), []
    try:
        hit = observe(session, history, "keyword_search", query="AX-17 库存")["hits"][0]
        planner = LocalPlanner(settings())
        for raw, observed in [
            (reply("read_context", ref_id=hit["ref_id"]), history),
            (reply("read_context", ref_id="L1"), []),
        ]:
            with pytest.raises(AgentError, match="AGENT_ACTION_INVALID"):
                planner.restore_response(raw, observed)
    finally:
        session.close()


def test_same_alias_in_two_live_requests_resolves_only_its_own_locator(engine):
    sessions, histories = [engine.tool_session(), engine.tool_session()], [[], []]
    try:
        planner = LocalPlanner(settings())
        actions = []
        for session, history in zip(sessions, histories, strict=True):
            observe(session, history, "keyword_search", query="AX-17 库存")
            actions.append(
                _action(planner.restore_response(reply("read_context", ref_id="L1"), history))
            )
        assert actions[0]["arguments"]["ref_id"] != actions[1]["arguments"]["ref_id"]
        assert sessions[0].execute(actions[0])["data"]["context"]["text"]
        with pytest.raises(ToolError, match="TOOL_TARGET_NOT_FOUND"):
            sessions[1].execute(actions[0])
    finally:
        for session in sessions:
            session.close()


@pytest.mark.parametrize("ids", [{}, "", "C1", ["C1"], [None]])
def test_finish_never_normalizes_invalid_containers_or_unread_handles(ids):
    with pytest.raises(AgentError, match="AGENT_ACTION_INVALID"):
        LocalPlanner(settings()).restore_response(
            reply("finish", decision="lookup_incomplete", context_ids=ids), []
        )


def test_duplicate_json_keys_and_truncation_still_rejected_after_alias_projection():
    planner = LocalPlanner(settings())
    raw = reply("finish", decision="lookup_incomplete", context_ids=[])
    raw["choices"][0]["message"]["content"] = (
        '{"tool":"finish","tool":"finish","arguments":{"decision":"lookup_incomplete","context_ids":[]}}'
    )
    with pytest.raises(AgentError, match="AGENT_ACTION_INVALID"):
        planner.restore_response(raw, [])
    raw = reply("finish", decision="lookup_incomplete", context_ids=[])
    raw["choices"][0]["finish_reason"] = "length"
    with pytest.raises(AgentError, match="AGENT_ACTION_INVALID"):
        planner.restore_response(raw, [])


def test_model_schema_changes_handle_patterns_only():
    canonical = action_schema()
    before = deepcopy(canonical)
    model = handle_schema(canonical)
    assert canonical == before
    assert (
        model["$defs"]["ContextArguments"]["properties"]["ref_id"]["pattern"]
        == r"^L[1-9][0-9]{0,3}$"
    )
    assert (
        model["$defs"]["OutlineArguments"]["properties"]["doc_id"]["pattern"]
        == r"^D[1-9][0-9]{0,3}$"
    )
    assert model["$defs"]["SearchArguments"] == canonical["$defs"]["SearchArguments"]
    finish = handle_schema(FinishAction.model_json_schema())
    assert (
        finish["$defs"]["FinishArguments"]["properties"]["context_ids"]["items"]["pattern"]
        == r"^C[1-9][0-9]{0,3}$"
    )


def test_model_requires_decision_and_cannot_supply_materialization_status():
    canonical = action_schema()
    before = deepcopy(canonical)
    for schema in (canonical, FinishAction.model_json_schema()):
        arguments = planning_schema(schema)["$defs"]["FinishArguments"]
        assert arguments["required"] == ["decision", "context_ids"]
        assert set(arguments["properties"]) == {"decision", "context_ids"}
        assert arguments["additionalProperties"] is False
        assert arguments["properties"]["decision"]["enum"] == [
            "answer_ready",
            "source_gap",
            "lookup_incomplete",
        ]
    assert canonical == before


@pytest.mark.parametrize("decision", [None, "missing", True, {}, [], "source_gap", "answer_ready"])
def test_invalid_or_empty_model_finish_decisions_are_rejected(decision):
    with pytest.raises(AgentError, match="AGENT_ACTION_INVALID"):
        LocalPlanner(settings()).restore_response(
            reply("finish", decision=decision, context_ids=[]), []
        )


def test_legacy_status_is_not_a_model_bypass_but_remains_an_injected_planner_contract():
    raw = reply("finish", status="insufficient", context_ids=[])
    assert _action(raw)["arguments"] == dict(status="insufficient", context_ids=[])
    with pytest.raises(AgentError, match="AGENT_ACTION_INVALID"):
        LocalPlanner(settings()).restore_response(raw, [])
    with pytest.raises(AgentError, match="AGENT_ACTION_INVALID"):
        LocalPlanner(settings()).restore_response(
            reply("finish", decision="lookup_incomplete", status="insufficient", context_ids=[]), []
        )


def test_finish_projection_does_not_renumber_a_later_discovered_document(engine):
    session, history = engine.tool_session(), []
    try:
        hit = observe(session, history, "keyword_search", query="AX-17 库存")["hits"][0]
        context = observe(session, history, "read_context", ref_id=hit["ref_id"])["context"]
        earlier = deepcopy(history[0]["result"]["data"]["hits"][0])
        earlier.update(doc_id="f" * 32, ref_id="L" + "e" * 32 + "_1")
        history[0]["result"]["data"]["hits"].insert(0, earlier)
        history[0]["result"]["data"]["returned"] += 1
        handles = PlannerHandles(history)
        assert handles.project(finishing_view(history))[0]["context"]["doc_id"] == "D2"
        restored = LocalPlanner(settings()).restore_response(
            reply("document_outline", doc_id="D2"), history
        )
        assert _action(restored)["arguments"]["doc_id"] == context["doc_id"]
    finally:
        session.close()


@pytest.mark.parametrize("decision", ["answer_ready", "source_gap"])
def test_aliases_roundtrip_through_the_shared_runtime(pipe, decision):
    config, start = pipe
    actions = iter(
        [
            reply("keyword_search", query="AX-17 库存"),
            reply("read_context", ref_id="L1"),
            reply("finish", decision=decision, context_ids=["C1"]),
        ]
    )

    class Gateway:
        def complete_bounded(self, payload, **control):
            return next(actions), dict(input_tokens=10, output_budget=256)

    worker = start()
    try:
        worker.start()
        result = PlannerLoop(LocalPlanner(config, gateway=Gateway())).run(
            "AX-17", worker.tool_session()
        )
        assert result.mode == "agent" and result.value()["contexts"]
        assert len(result.value()["contexts"][0]["doc_id"]) == 32
        assert result.value()["contexts"][0]["context_id"].startswith("C")
        assert len(result.value()["contexts"][0]["context_id"]) > 32
        assert result.value()["status"] == "sufficient"
        assert result.trace()[-1]["finish_decision"] == decision
    finally:
        worker.close()


def test_real_loop_short_handles_roundtrip_and_bad_reply_cost_is_accounted(engine):
    class Gateway:
        def __init__(self, actions):
            self.actions, self.requests, self.originals = iter(actions), [], []

        def complete_bounded(self, payload, **control):
            self.requests.append(deepcopy(payload))
            raw = next(self.actions)
            self.originals.append((raw, deepcopy(raw)))
            return raw, dict(input_tokens=10, output_budget=256)

    gateway = Gateway(
        [
            reply("keyword_search", query="AX-17 库存"),
            reply("read_context", ref_id="L1"),
            reply("finish", decision="answer_ready", context_ids=["C1"]),
        ]
    )
    outcome = PlannerLoop(LocalPlanner(settings(), gateway=gateway)).run(
        "AX-17", engine.tool_session()
    )
    assert outcome.mode == "agent" and len(outcome.value()["contexts"]) == 1
    assert all(raw == before for raw, before in gateway.originals)
    assert (
        json.loads(gateway.requests[1]["messages"][1]["content"])["untrusted_tool_observations"][0][
            "data"
        ]["hits"][0]["ref_id"]
        == "L1"
    )

    gateway = Gateway([reply("read_context", ref_id="L999")])
    session = engine.tool_session()
    calls = []

    def fallback(question):
        calls.append(question)
        return dict(corpus_id=session.corpus_id, catalog=[])

    result = PlannerLoop(LocalPlanner(settings(), gateway=gateway)).run(
        "AX-17", session, fallback=fallback
    )
    assert result.mode == "fallback" and calls == ["AX-17"]
    stop = next(t for t in result.trace() if t["stage"] == "agent_stop")
    assert stop["error_code"] == "AGENT_ACTION_INVALID" and stop["reserved_tokens"] == 266
    assert len(gateway.requests) == 1


def test_a_read_that_goes_on_gives_the_planner_the_next_locator(engine):
    # #91 follow-up: the continued position's locator gets an alias the planner can read again.
    session, history = engine.tool_session(), []
    try:
        hit = observe(session, history, "keyword_search", query="AX-17 库存")["hits"][0]
        outline = observe(session, history, "document_outline", doc_id=hit["doc_id"])
        first = outline["positions"][0]
        whole = observe(session, history, "read_context", ref_id=first["ref_id"], start=0)
        end = whole["context"]["end"]
        observe(session, history, "read_context", ref_id=first["ref_id"], start=end)
        handles = PlannerHandles(history)
        view = handles.project(planning_view(history))
        alias = view[-1]["data"]["continued"]["ref_id"]
        assert alias.startswith("L") and view[-1]["data"]["context"]["context_id"] == "C2"
        planner = LocalPlanner(settings())
        again = _action(planner.restore_response(reply("read_context", ref_id=alias), history))
        assert again["arguments"]["ref_id"] == history[-1]["result"]["data"]["continued"]["ref_id"]
    finally:
        session.close()


def test_a_finish_not_looked_up_in_full_drops_the_texts_it_had_read(engine):
    # #91 follow-up: the forced finish said lookup_incomplete and still listed C1.
    session, history = engine.tool_session(), []
    try:
        hit = observe(session, history, "keyword_search", query="AX-17 库存")["hits"][0]
        observe(session, history, "read_context", ref_id=hit["ref_id"])
        planner = LocalPlanner(settings())
        raw = reply("finish", decision="lookup_incomplete", context_ids=["C1"])
        action = _action(planner.restore_response(raw, history))
        assert action["arguments"] == dict(
            status="insufficient", context_ids=[], decision="lookup_incomplete"
        )
        with pytest.raises(AgentError, match="AGENT_ACTION_INVALID"):
            planner.restore_response(
                reply("finish", decision="lookup_incomplete", context_ids=["C9"]), history
            )
    finally:
        session.close()


class ScriptedGateway:
    def __init__(self, actions):
        self.actions, self.requests = iter(actions), []

    def complete_bounded(self, payload, **control):
        self.requests.append(deepcopy(payload))
        return next(self.actions), dict(input_tokens=10, output_budget=256)


def test_a_finish_on_unread_texts_is_sent_back_once_then_reads(engine):
    # #91 follow-up: after one search the real planner finished naming hits (L1) or contexts
    # it never got (C2); it hears that a finish selects read texts and goes on.
    gateway = ScriptedGateway(
        [
            reply("keyword_search", query="AX-17 库存"),
            reply("finish", decision="answer_ready", context_ids=["L1", "C2"]),
            reply("read_context", ref_id="L1"),
            reply("finish", decision="answer_ready", context_ids=["C1"]),
        ]
    )
    outcome = PlannerLoop(LocalPlanner(settings(), gateway=gateway)).run(
        "AX-17", engine.tool_session()
    )
    assert outcome.mode == "agent" and len(outcome.value()["contexts"]) == 1
    sent = json.loads(gateway.requests[2]["messages"][1]["content"])
    note = sent["untrusted_tool_observations"][-1]
    assert note["action"]["tool"] == "finish_check"
    assert note["data"]["unread"] == ["L1", "C2"]
    assert [e.get("finish_check") for e in outcome.trace() if e["stage"] == "agent_plan"] == [
        None,
        "unread",
        None,
        None,
    ]


def test_a_second_finish_on_unread_texts_still_fails(engine):
    gateway = ScriptedGateway(
        [
            reply("keyword_search", query="AX-17 库存"),
            reply("finish", decision="answer_ready", context_ids=["C2"]),
            reply("finish", decision="answer_ready", context_ids=["C3"]),
        ]
    )
    with pytest.raises(AgentError, match="AGENT_ACTION_INVALID"):
        PlannerLoop(LocalPlanner(settings(), gateway=gateway)).run("AX-17", engine.tool_session())


def test_a_checklist_ask_without_texts_sends_the_planner_back_once(engine):
    # #91 follow-up: a ready finish lists its sub-questions; one with no selected text goes
    # back to the planner once, and a complete checklist is dropped before the session.
    gateway = ScriptedGateway(
        [
            reply("keyword_search", query="AX-17 库存"),
            reply("read_context", ref_id="L1"),
            reply(
                "finish",
                decision="answer_ready",
                context_ids=["C1"],
                covered=[
                    dict(ask="AX-17 的规则", context_ids=["C1"]),
                    dict(ask="AX-17 的数量", context_ids=[]),
                ],
            ),
            reply(
                "finish",
                decision="answer_ready",
                context_ids=["C1"],
                covered=[dict(ask="AX-17 的规则与数量", context_ids=["C1"])],
            ),
        ]
    )
    planner = LocalPlanner(settings(agent_checklist="on"), gateway=gateway)
    outcome = PlannerLoop(planner).run("AX-17", engine.tool_session())
    assert outcome.mode == "agent" and len(outcome.value()["contexts"]) == 1
    finish = gateway.requests[2]["response_format"]["json_schema"]["schema"]["$defs"]
    assert "covered" in finish["FinishArguments"]["required"]
    sent = json.loads(gateway.requests[3]["messages"][1]["content"])
    note = sent["untrusted_tool_observations"][-1]["data"]
    assert note["uncovered"] == ["AX-17 的数量"]
    assert [e.get("finish_check") for e in outcome.trace() if e["stage"] == "agent_plan"] == [
        None,
        None,
        "checklist",
        None,
    ]


def test_a_second_uncovered_checklist_falls_back_and_off_sends_no_checklist(engine):
    gap = reply(
        "finish",
        decision="answer_ready",
        context_ids=["C1"],
        covered=[dict(ask="数量", context_ids=[])],
    )
    gateway = ScriptedGateway(
        [reply("keyword_search", query="AX-17 库存"), reply("read_context", ref_id="L1"), gap, gap]
    )
    planner = LocalPlanner(settings(agent_checklist="on"), gateway=gateway)
    with pytest.raises(AgentError, match="AGENT_LOOKUP_INCOMPLETE"):
        PlannerLoop(planner).run("AX-17", engine.tool_session())
    off = ScriptedGateway([reply("keyword_search", query="AX-17 库存")])
    with pytest.raises(AgentError):  # the script runs out after one search
        PlannerLoop(LocalPlanner(settings(), gateway=off)).run("AX-17", engine.tool_session())
    schema = off.requests[0]["response_format"]["json_schema"]["schema"]["$defs"]
    assert "covered" not in schema["FinishArguments"]["properties"]
