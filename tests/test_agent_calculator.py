"""#86 step 2a: the agent's fixed calculator over texts it has read, off by default."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agent_plain import PLAIN_AGENT
from test_persistent_index import FakeFactory, SyntheticEmbedding, make_snapshot

from kb_agent.agents.handles import PlannerHandles, handle_schema
from kb_agent.agents.planner import (
    CALCULATOR_PROMPT,
    PLANNER_PROMPT,
    LocalPlanner,
    planning_view,
)
from kb_agent.agents.tools import ACTION, CALCULATOR_ACTION, ToolError, action_schema
from kb_agent.config import LocalSettings
from kb_agent.retrieval.library import LibraryRetriever
from kb_agent.retrieval.persistent import IndexStore

# Self-made figures; no real issuer.
TEXTS = (
    "自编公司营业收入 55 亿元，上年营业收入 44 亿元。",
    "境外收入 11 亿元，报销流程由负责人审批。",
)


@pytest.fixture
def engine(tmp_path):
    def open_with(calculator):
        settings = LocalSettings(
            data_dir=tmp_path, rerank_enabled=False, agent_calculator=calculator
        )
        return LibraryRetriever(settings, embedder=embedding, indexes=indexes)

    embedding = SyntheticEmbedding()
    indexes = IndexStore(tmp_path, client_factory=FakeFactory())
    with indexes.build(make_snapshot(tmp_path, embedding, texts=TEXTS), embedding):
        pass
    return open_with


def call(session, tool, **arguments):
    return session.execute(dict(tool=tool, arguments=arguments))["data"]


def read_all(session):
    contexts = []
    for query in ("营业收入", "境外收入"):
        hit = call(session, "keyword_search", query=query, top_k=1)["hits"][0]
        contexts.append(call(session, "read_context", ref_id=hit["ref_id"])["context"])
    return contexts


def test_off_by_default_the_schema_and_prompt_are_unchanged():
    assert action_schema() == ACTION.json_schema()
    assert "calculate" not in json.dumps(action_schema())
    assert "calculate" in json.dumps(action_schema(True))
    planner = LocalPlanner(LocalSettings(data_dir=Path("."), **PLAIN_AGENT), gateway=object())
    assert planner.calculator is False and planner.action_adapter is ACTION
    on = LocalPlanner(
        LocalSettings(data_dir=Path("."), agent_calculator="on", **PLAIN_AGENT), gateway=object()
    )
    assert on.calculator is True and on.action_adapter is CALCULATOR_ACTION
    assert CALCULATOR_PROMPT not in PLANNER_PROMPT


def test_a_calculation_over_read_texts_returns_result_and_formula(engine):
    with engine("on") as retriever:
        session = retriever.tool_session()
        revenue, overseas = read_all(session)
        data = call(
            session,
            "calculate",
            op="yoy",
            inputs=[
                dict(context_id=revenue["context_id"], figure="55亿元"),
                dict(context_id=revenue["context_id"], figure="44亿元"),
            ],
        )
        assert data["calculation"]["result"] == "25.00%"
        assert data["calculation"]["formula"] == "(55亿元 − 44亿元) ÷ 44亿元 × 100% = 25.00%"
        assert data["calculation"]["calculation_id"] == "K1"
        share = call(
            session,
            "calculate",
            op="share",
            inputs=[
                dict(context_id=overseas["context_id"], figure="11亿元"),
                dict(context_id=revenue["context_id"], figure="55亿元"),
            ],
        )["calculation"]
        assert share["result"] == "20.00%" and share["calculation_id"] == "K2"
        # Only calculations whose inputs were all selected go on with the answer.
        assert [c["calculation_id"] for c in session.calculations([revenue["context_id"]])] == [
            "K1"
        ]
        both = [revenue["context_id"], overseas["context_id"]]
        assert [c["calculation_id"] for c in session.calculations(both)] == ["K1", "K2"]


def test_a_figure_the_text_does_not_give_is_refused_and_the_session_goes_on(engine):
    with engine("on") as retriever:
        session = retriever.tool_session()
        revenue, _ = read_all(session)
        data = call(
            session,
            "calculate",
            op="diff",
            inputs=[
                dict(context_id=revenue["context_id"], figure="66亿元"),
                dict(context_id=revenue["context_id"], figure="44亿元"),
            ],
        )
        assert data == dict(calculation=None, refused="CALC_NOT_IN_SOURCE")
        assert session.calculations([revenue["context_id"]]) == []
        # A context this session never returned is not a target at all.
        unknown = "C" + "0" * 32 + "_9"
        with pytest.raises(ToolError, match="TOOL_TARGET_NOT_FOUND"):
            call(
                session,
                "calculate",
                op="diff",
                inputs=[dict(context_id=unknown, figure="55亿元")] * 2,
            )


def test_without_the_calculator_the_action_is_invalid(engine):
    with engine("off") as retriever:
        session = retriever.tool_session()
        revenue, _ = read_all(session)
        with pytest.raises(ToolError, match="TOOL_INVALID"):
            call(
                session,
                "calculate",
                op="yoy",
                inputs=[dict(context_id=revenue["context_id"], figure="55亿元")] * 2,
            )


def test_the_planner_sees_calculations_and_its_aliases_resolve(engine):
    with engine("on") as retriever:
        session = retriever.tool_session()
        observations = []
        for query in ("营业收入",):
            action = dict(tool="keyword_search", arguments=dict(query=query, top_k=1))
            observations.append(dict(action=action, result=session.execute(action)))
            hit = observations[-1]["result"]["data"]["hits"][0]
            action = dict(tool="read_context", arguments=dict(ref_id=hit["ref_id"]))
            observations.append(dict(action=action, result=session.execute(action)))
        handles = PlannerHandles(observations)
        model_action = dict(
            tool="calculate",
            arguments=dict(
                op="yoy",
                inputs=[
                    dict(context_id="C1", figure="55亿元"),
                    dict(context_id="C1", figure="44亿元"),
                ],
            ),
        )
        real = handles.expand(model_action)
        result = session.execute(real)
        observations.append(dict(action=real, result=result))
        view = PlannerHandles(observations).project(planning_view(observations))
        assert view[-1]["data"]["calculation"]["inputs"][0]["context_id"] == "C1"
        assert view[-1]["data"]["calculation"]["result"] == "25.00%"
        schema = json.dumps(handle_schema(action_schema(True)))
        assert '"^C[1-9][0-9]{0,3}$"' in schema


def test_the_calculator_is_offered_only_after_a_text_has_been_read(monkeypatch):
    """Offered from the start, it made the real planner give up after its first search."""
    seen = []
    planner = LocalPlanner(
        LocalSettings(data_dir=Path("."), agent_calculator="on", **PLAIN_AGENT), gateway=object()
    )
    monkeypatch.setattr(planner, "_complete", lambda question, data, **kw: seen.append(kw))
    search = dict(
        action=dict(tool="keyword_search", arguments=dict(query="营业收入", top_k=1)),
        result=dict(data=dict(hits=[], returned=0)),
    )
    planner.plan("问题", [search], output_tokens=8, token_limit=100, deadline=None, cancelled=None)
    assert seen[-1]["prompt"] == PLANNER_PROMPT
    assert "calculate" not in json.dumps(seen[-1]["schema"])
    read = dict(action=dict(tool="read_context", arguments=dict(ref_id="L1")), result={})
    monkeypatch.setattr("kb_agent.agents.planner.PlannerHandles", lambda observations: _Same())
    monkeypatch.setattr("kb_agent.agents.planner.planning_view", lambda observations: [])
    planner.plan(
        "问题", [search, read], output_tokens=8, token_limit=100, deadline=None, cancelled=None
    )
    assert seen[-1]["prompt"] == PLANNER_PROMPT + CALCULATOR_PROMPT
    assert "calculate" in json.dumps(seen[-1]["schema"])


class _Same:
    def project(self, value):
        return value
