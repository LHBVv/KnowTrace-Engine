"""#92: one declaration per agent tool, and the optional tools one request may use."""

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import get_args

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agent_plain import PLAIN_AGENT
from test_agent_loop import (
    SEARCH,
    ScriptPlanner,
    engine,  # noqa: F401  (fixture)
    finish_previous,
    fixed_callback,
    library,  # noqa: F401  (fixture)
    read_previous,
)

from kb_agent.agents.loop import AgentError, PlannerLoop
from kb_agent.agents.network_planner import NetworkPlanner
from kb_agent.agents.network_tools import NETWORK_ACTION
from kb_agent.agents.planner import CALCULATOR_PROMPT, CATALOG_PROMPT, PLANNER_PROMPT, LocalPlanner
from kb_agent.agents.registry import (
    ACTIONS,
    BY_NAME,
    DATA_TOOLS,
    OPTIONAL,
    PROVIDED,
    RELATION_PROMPT,
    SPECS,
    ToolProfile,
    ToolProfileError,
)
from kb_agent.agents.tools import ACTION, LOCAL_ACTIONS, ToolError
from kb_agent.config import LocalSettings
from kb_agent.qa import tasks
from kb_agent.qa.pipeline import PipelineError, QAPipeline

APP = Path(__file__).resolve().parents[1] / "src" / "kb_agent" / "web" / "app.js"


def tools_of(adapter):
    return set(adapter.json_schema()["discriminator"]["mapping"])


def settings(**options):
    return LocalSettings(data_dir=Path("."), **(PLAIN_AGENT | options))


def test_every_list_that_names_tools_matches_the_registry():
    assert set(ACTIONS) == tools_of(LOCAL_ACTIONS) | tools_of(NETWORK_ACTION)
    assert tasks.TOOLS == set(ACTIONS)
    assert OPTIONAL == (
        "search_each_filing",
        "calculate",
        "load_skill",
        "list_filings",
        "relation_lookup",
        "finish_check",
    )
    # The filing search returns locators like a search (#91 follow-up); the rest are data.
    assert DATA_TOOLS == {*OPTIONAL} - {"search_each_filing"}
    assert PROVIDED == ("relation_lookup",)
    # The page names every action the way the registry does.
    table = re.search(r"const toolText = \{(.*?)\};", APP.read_text(encoding="utf-8")).group(1)
    page = dict(re.findall(r'(\w+): "([^"]*)"', table))
    assert page == {name: BY_NAME[name].label for name in ACTIONS}


def test_every_option_is_an_on_off_setting_and_only_the_measured_ones_default_on():
    fields = LocalSettings.model_fields
    measured = {"agent_finish_check", "agent_relation_lookup", "agent_filing_search"}
    for spec in SPECS:
        if spec.option is not None:
            assert fields[spec.option].default == ("on" if spec.option in measured else "off")
            assert set(get_args(fields[spec.option].annotation)) == {"off", "on"}
    assert ToolProfile.from_settings(settings()).enabled == frozenset()
    every = {spec.option: "on" for spec in SPECS if spec.option}
    assert ToolProfile.from_settings(settings(**every)).enabled == set(OPTIONAL)


@pytest.mark.parametrize("names", ["calculate", ["calculate", "web_search"], [1], [None], 3])
def test_a_profile_names_only_optional_tools(names):
    with pytest.raises(ToolProfileError, match="TOOL_PROFILE_INVALID"):
        ToolProfile.of(names)


def test_a_profile_rejects_hand_made_values():
    for value in (dict(enabled={"calculate"}), dict(enabled=frozenset(), parent="short")):
        with pytest.raises(ToolProfileError, match="TOOL_PROFILE_INVALID"):
            ToolProfile(**value)


def test_a_derived_profile_only_narrows_and_names_its_parent():
    parent = ToolProfile.of(["calculate", "load_skill"])
    child = parent.narrow(["calculate"])
    assert child.enabled == {"calculate"} and child.parent == parent.digest
    assert parent.narrow([]).enabled == frozenset()
    with pytest.raises(ToolProfileError, match="TOOL_PROFILE_WIDENED"):
        parent.narrow(["calculate", "list_filings"])
    with pytest.raises(ToolProfileError, match="TOOL_PROFILE_WIDENED"):
        child.narrow(["load_skill"])  # A sibling's tool is not a grandchild's.
    grandchild = child.narrow(["calculate"])
    assert grandchild.parent == child.digest != parent.digest
    # Same tools, different lineage: the record tells them apart.
    assert child.digest != ToolProfile.of(["calculate"]).digest
    assert child.record() == dict(enabled=["calculate"], digest=child.digest, parent=parent.digest)
    assert ToolProfile.of(OPTIONAL[::-1]).record()["enabled"] == list(OPTIONAL)


def capture(planner, monkeypatch):
    seen = []
    monkeypatch.setattr(planner, "_complete", lambda question, data, **kw: seen.append(kw))
    return seen


def plan(planner, observations=(), **kw):
    planner.plan(
        "问题",
        list(observations),
        output_tokens=8,
        token_limit=100,
        deadline=None,
        cancelled=None,
        **kw,
    )


def test_the_settings_profile_given_explicitly_plans_byte_for_byte_the_same(monkeypatch):
    for options in ({}, dict(agent_calculator="on", agent_mcp_catalog="on")):
        planner = LocalPlanner(settings(**options), gateway=object())
        seen = capture(planner, monkeypatch)
        plan(planner)
        plan(planner, tools=ToolProfile.from_settings(planner.settings))
        assert json.dumps(seen[0], ensure_ascii=False, default=str) == json.dumps(
            seen[1], ensure_ascii=False, default=str
        )


def reply(action):
    content = json.dumps(action, ensure_ascii=False)
    return dict(choices=[dict(finish_reason="stop", message=dict(content=content))])


CATALOG = dict(tool="list_filings", arguments=dict(company="自编公司", year=2025))


def test_a_request_profile_widens_one_planning_call_and_its_decoding(monkeypatch):
    planner = LocalPlanner(settings(), gateway=object())  # every option off
    seen = capture(planner, monkeypatch)
    plan(planner, tools=ToolProfile.of(["list_filings"]))
    assert seen[-1]["prompt"] == PLANNER_PROMPT + CATALOG_PROMPT
    assert "list_filings" in json.dumps(seen[-1]["schema"])
    assert (
        "list_filings"
        in planner.restore_response(reply(CATALOG), [])["choices"][0]["message"]["content"]
    )
    # The next call without a profile is the settings' again, decoding included.
    plan(planner)
    assert seen[-1]["prompt"] == PLANNER_PROMPT and "list_filings" not in json.dumps(seen[-1])
    with pytest.raises(AgentError, match="AGENT_ACTION_INVALID"):
        planner.restore_response(reply(CATALOG), [])


def test_the_calculator_of_a_profile_still_waits_for_a_read(monkeypatch):
    planner = LocalPlanner(settings(), gateway=object())
    seen = capture(planner, monkeypatch)
    plan(planner, tools=ToolProfile.of(["calculate"]))
    assert seen[-1]["prompt"] == PLANNER_PROMPT
    monkeypatch.setattr("kb_agent.agents.planner.PlannerHandles", lambda observations: _Same())
    monkeypatch.setattr("kb_agent.agents.planner.planning_view", lambda observations: [])
    read = dict(action=dict(tool="read_context", arguments=dict(ref_id="L1")), result={})
    plan(planner, [read], tools=ToolProfile.of(["calculate"]))
    assert seen[-1]["prompt"] == PLANNER_PROMPT + CALCULATOR_PROMPT


class _Same:
    def project(self, value):
        return value


def test_a_request_profile_decodes_only_for_the_planner_that_planned_it(monkeypatch):
    first = LocalPlanner(settings(), gateway=object())
    second = LocalPlanner(settings(), gateway=object())
    capture(first, monkeypatch)
    plan(first, tools=ToolProfile.of(["list_filings"]))
    with pytest.raises(AgentError, match="AGENT_ACTION_INVALID"):
        second.restore_response(reply(CATALOG), [])


def test_local_options_never_shadow_the_network_planners_actions():
    on = settings(agent_calculator="on", agent_skills="on", agent_mcp_catalog="on")
    planner = NetworkPlanner(on, SimpleNamespace(), gateway=object())
    assert planner.action_adapter is NETWORK_ACTION
    assert LocalPlanner(on, gateway=object()).action_adapter is not ACTION


def test_a_request_profile_reaches_the_session_and_every_planning_call(engine):  # noqa: F811
    profile = ToolProfile.of(["calculate"])
    session = engine.tool_session(tools=profile)
    assert session.tool_profile is profile
    assert "calculate" in json.dumps(session.action_adapter.json_schema())
    planner = ScriptPlanner([SEARCH, read_previous, finish_previous])
    fallback, _ = fixed_callback(session)
    result = PlannerLoop(planner).run("AX-17库存规则", session, fallback=fallback)
    assert result.mode == "agent"
    assert [call["tools"] for call in planner.calls] == [profile] * 3
    # Without one the settings decide and nothing new reaches the planner.
    engine.settings = engine.settings.model_copy(update=PLAIN_AGENT)
    plain = engine.tool_session()
    assert not hasattr(plain, "tool_profile")
    assert getattr(plain, "action_adapter", ACTION) is ACTION
    planner = ScriptPlanner([SEARCH, read_previous, finish_previous])
    fallback, _ = fixed_callback(plain)
    PlannerLoop(planner).run("AX-17库存规则", plain, fallback=fallback)
    assert all("tools" not in call for call in planner.calls)
    with pytest.raises(ToolError, match="TOOL_INVALID"):
        engine.tool_session().execute(dict(tool="calculate", arguments=dict(op="sum", inputs=[])))


def test_the_pipeline_takes_a_profile_for_the_local_agent_only():
    pipeline = QAPipeline.__new__(QAPipeline)
    with pytest.raises(PipelineError, match="QA_FAILED"):
        pipeline.answer("问题", tools=["calculate"])
    pipeline.settings, pipeline.agent = SimpleNamespace(support_check=False), None
    with pytest.raises(PipelineError, match="QA_STRATEGY_INVALID"):
        pipeline.answer("问题", tools=ToolProfile.of(["calculate"]))


# --- #92 step 2: provided tools, relation_lookup first ---------------------------------


def test_provided_tools_join_the_union_without_changing_the_old_validators():
    from kb_agent.agents.tools import CALCULATOR_ACTION, action_adapter

    assert action_adapter() is ACTION and action_adapter(True) is CALCULATOR_ACTION
    widened = action_adapter(provided=["relation_lookup"])
    assert widened is action_adapter(provided=("relation_lookup",))
    assert tools_of(widened) == tools_of(ACTION) | {"relation_lookup"}
    with pytest.raises(ValueError):
        action_adapter(provided=["web_search"])
    for arguments in (dict(name="自编", hops=True), dict(name="自编", hops=3), dict(name=" ")):
        with pytest.raises(ValueError):
            widened.validate_json(
                json.dumps(dict(tool="relation_lookup", arguments=arguments)), strict=True
            )


def relation(doc_id, position_id):
    return dict(
        subject="自编子公司",
        subject_type="subsidiary",
        predicate="subsidiary_of",
        object="自编集团",
        object_type="company",
        doc_id=doc_id,
        position_id=position_id,
        location="第 3 页",
        company="自编集团",
        quote="自编子公司为自编集团全资子公司",
    )


def build_store(settings, corpus_id):
    from kb_agent.graph.store import GraphStore
    from kb_agent.graph.tool import store_path

    with GraphStore(store_path(settings), corpus_id) as store:
        store.add([relation("a" * 32, "p1")], ["p1"])


def test_the_provider_serves_only_a_store_of_this_corpus(tmp_path):
    from kb_agent.graph.tool import provider, store_path

    local = LocalSettings(data_dir=tmp_path)
    assert provider(local, "corpus-a") is None  # Nothing built.
    build_store(local, "corpus-a")
    assert provider(local, "corpus-b") is None  # Built for another version.
    lookup = provider(local, "corpus-a")
    data = lookup(dict(name="自编集团", hops=1))
    assert data["clue_only"] is True and data["sections"][0]["title"] == "子公司"
    # The session turns the document into a locator (#91 follow-up); see the agent test.
    assert data["sections"][0]["relations"][0]["sources"][0]["doc_id"] == "a" * 32
    assert data["sections"][0]["relations"][0]["sources"][0]["quote"].startswith("自编子公司")
    two = lookup(dict(name="自编集团", hops=2))
    assert two["relations"][0]["object"] == "自编集团"
    store_path(local).unlink()
    assert lookup(dict(name="自编集团", hops=1)) == dict(refused="GRAPH_UNAVAILABLE")
    assert not store_path(local).exists()  # A call never creates a store.


def test_a_planner_offers_a_provided_tool_with_its_sentence(monkeypatch):
    planner = LocalPlanner(settings(agent_relation_lookup="on"), gateway=object())
    assert planner.provided == ("relation_lookup",)
    seen = capture(planner, monkeypatch)
    plan(planner)
    assert seen[-1]["prompt"] == PLANNER_PROMPT + RELATION_PROMPT
    assert "relation_lookup" in json.dumps(seen[-1]["schema"])
    off = LocalPlanner(settings(), gateway=object())
    seen = capture(off, monkeypatch)
    plan(off, tools=ToolProfile.of(["relation_lookup"]))
    assert seen[-1]["prompt"] == PLANNER_PROMPT + RELATION_PROMPT
    lookup = dict(tool="relation_lookup", arguments=dict(name="自编集团"))
    assert (
        "relation_lookup"
        in off.restore_response(reply(lookup), [])["choices"][0]["message"]["content"]
    )


def test_a_provided_tool_without_a_store_is_simply_not_offered(engine):  # noqa: F811
    session = engine.tool_session(tools=ToolProfile.of(["relation_lookup", "calculate"]))
    assert session.tools_unavailable == ("relation_lookup",)
    assert session.tool_profile.enabled == {"calculate"}
    assert "relation_lookup" not in tools_of(session.action_adapter)
    with pytest.raises(ToolError, match="TOOL_INVALID"):
        session.execute(dict(tool="relation_lookup", arguments=dict(name="自编集团")))


def test_an_agent_takes_relations_as_leads_then_reads_the_source(engine):  # noqa: F811
    from kb_agent.agents.handles import PlannerHandles
    from kb_agent.agents.planner import planning_view
    from kb_agent.qa.process import tool_step

    first = engine.tool_session()
    build_store(engine.settings, first.corpus_id)
    first.close()
    profile = ToolProfile.of(["relation_lookup"])
    session = engine.tool_session(tools=profile)
    assert session.tool_profile is profile and not hasattr(session, "tools_unavailable")
    lookup = dict(tool="relation_lookup", arguments=dict(name="自编集团", hops=1))
    planner = ScriptPlanner([lookup, SEARCH, read_previous, finish_previous])
    fallback, _ = fixed_callback(session)
    result = PlannerLoop(planner).run("AX-17库存规则", session, fallback=fallback)
    assert result.mode == "agent" and result.value()["status"] == "sufficient"
    observed = planner.calls[1]["observations"][0]
    assert observed["result"]["data"]["clue_only"] is True
    view = PlannerHandles([observed]).project(planning_view([observed]))
    assert view[0]["data"]["sections"][0]["relations"][0]["subject"] == "自编子公司"
    step = tool_step(dict(step=1, elapsed_ms=1, **observed))
    assert set(step["result"]) == {"name", "sections", "clue_only"}


def test_a_long_relation_result_is_fitted_under_the_session_budget():
    from kb_agent.graph.tool import RESULT_BUDGET, SHORT_QUOTE, fit

    source = dict(company="自编集团", location="第 3 页", quote="长" * 300)
    relation = dict(subject="自编子公司", predicate="subsidiary_of", object="自编集团")
    profile = dict(
        name="自编集团",
        clue_only=True,
        sections=[
            dict(
                predicate="subsidiary_of",
                title="子公司",
                relations=[dict(relation, sources=[source] * 3) for _ in range(30)],
            )
        ],
    )
    fitted = fit(profile)
    assert len(json.dumps(fitted, ensure_ascii=False).encode()) <= RESULT_BUDGET
    assert fitted["truncated"] is True and fitted["total"] == 30
    kept = fitted["sections"][0]["relations"]
    assert len(kept) == fitted["shown"] and all(len(r["sources"]) == 1 for r in kept)
    assert all(len(r["sources"][0]["quote"]) == SHORT_QUOTE for r in kept)
    hops = dict(name="自编集团", clue_only=True, relations=[dict(relation, source=source)] * 200)
    fitted = fit(hops)
    assert fitted["shown"] < fitted["total"] == 200
    assert len(json.dumps(fitted, ensure_ascii=False).encode()) <= RESULT_BUDGET
    small = dict(name="自编集团", clue_only=True, sections=[])
    assert fit(small) is small and fit(dict(refused="GRAPH_UNAVAILABLE")) == dict(
        refused="GRAPH_UNAVAILABLE"
    )


def test_a_broken_or_empty_store_is_unavailable_and_never_written(tmp_path):
    from kb_agent.graph.tool import provider, store_path

    local = LocalSettings(data_dir=tmp_path)
    path = store_path(local)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"")  # an empty file is not a store of this corpus
    assert provider(local, "corpus-a") is None and path.read_bytes() == b""
    path.write_bytes(b"not a database at all" * 50)
    assert provider(local, "corpus-a") is None
    assert path.read_bytes() == b"not a database at all" * 50


def test_a_broken_store_leaves_the_library_working(engine):  # noqa: F811
    from kb_agent.graph.tool import store_path

    path = store_path(engine.settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"garbage")
    session = engine.tool_session(tools=ToolProfile.of(["relation_lookup"]))
    assert session.tools_unavailable == ("relation_lookup",)
    assert session.execute(SEARCH)["data"]["returned"] >= 1


def test_a_finish_round_forgets_the_last_requests_validator(monkeypatch):
    planner = LocalPlanner(settings(), gateway=object())
    capture(planner, monkeypatch)
    plan(planner, tools=ToolProfile.of(["list_filings"]))
    planner.finish("问题", [], output_tokens=8, token_limit=100, deadline=None, cancelled=None)
    with pytest.raises(AgentError, match="AGENT_ACTION_INVALID"):
        planner.restore_response(reply(CATALOG), [])


def test_a_relation_source_in_the_library_comes_back_as_a_locator_to_read(engine):  # noqa: F811
    # #91 follow-up: one step from a relation to its original text, no document IDs shown.
    from kb_agent.agents.handles import PlannerHandles
    from kb_agent.agents.planner import planning_view
    from kb_agent.graph.store import GraphStore
    from kb_agent.graph.tool import store_path

    probe = engine.tool_session()
    hit = probe.execute(SEARCH)["data"]["hits"][0]
    corpus = probe.corpus_id
    probe.close()
    with GraphStore(store_path(engine.settings), corpus) as store:
        store.add(
            [dict(relation(hit["doc_id"], hit["position_id"]), location=hit["location"])],
            [hit["position_id"]],
        )
    session = engine.tool_session(tools=ToolProfile.of(["relation_lookup"]))
    action = dict(tool="relation_lookup", arguments=dict(name="自编集团"))
    data = session.execute(action)["data"]
    source = data["sections"][0]["relations"][0]["sources"][0]
    assert "doc_id" not in json.dumps(data) and source["ref_id"].startswith("L")
    read = session.execute(dict(tool="read_context", arguments=dict(ref_id=source["ref_id"])))
    assert read["data"]["context"]["source"]["location"] == hit["location"]
    history = [dict(action=action, result=dict(data=data))]
    view = PlannerHandles(history).project(planning_view(history))
    assert view[0]["data"]["sections"][0]["relations"][0]["sources"][0]["ref_id"] == "L1"
    session.close()
