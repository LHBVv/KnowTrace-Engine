"""#64: an answer_ready finish must cover the years and companies the question names."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_agent_loop import FinishingPlanner, ScriptPlanner, action
from test_persistent_index import FakeFactory, SyntheticEmbedding, make_snapshot

from kb_agent.agents.coverage import FINISH_CHECK_NOTE, coverage_gaps
from kb_agent.agents.handles import PlannerHandles
from kb_agent.agents.loop import AgentError, AgentLimits, PlannerLoop
from kb_agent.agents.planner import planning_view
from kb_agent.config import LocalSettings
from kb_agent.retrieval.companies import CompanyDirectory
from kb_agent.retrieval.library import LibraryRetriever
from kb_agent.retrieval.persistent import IndexStore

# Self-made figures; no real issuer.
TEXTS = (
    "自编公司 2025 年基本每股收益 1.20 元。",
    "自编公司 2024 年基本每股收益 1.00 元。",
)
QUESTION = "自编公司 2025 年的基本每股收益是多少？比 2024 年变化多少？"


def test_gaps_name_the_years_and_companies_no_selected_text_covers():
    rows = [
        dict(source_id="a", doc_company="自编甲股份有限公司", doc_stock_abbr="自编甲", text="甲"),
        dict(source_id="b", doc_company="自编乙股份有限公司", doc_stock_abbr="自编乙", text="乙"),
    ]
    directory = CompanyDirectory(rows)
    read = [dict(doc_id="a", text="自编甲 2025 年营业收入 55 亿元，上年 44 亿元。")]
    question = "自编甲和自编乙 2025 年营业收入比 2024 年各变化多少？"
    assert coverage_gaps(question, read, directory) == dict(
        missing_years=[2024], missing_companies=["自编乙"]
    )
    both = read + [dict(doc_id="b", text="自编乙 2024 年营业收入 30 亿元。")]
    assert coverage_gaps(question, both, directory) == {}
    assert coverage_gaps("自编甲的营业收入是多少？", read, directory) == {}
    assert coverage_gaps(question, read) == dict(missing_years=[2024])  # Years only.


@pytest.fixture
def engine(tmp_path):
    def open_with(check="on"):
        settings = LocalSettings(data_dir=tmp_path, rerank_enabled=False, agent_finish_check=check)
        return LibraryRetriever(settings, embedder=embedding, indexes=indexes)

    embedding = SyntheticEmbedding()
    indexes = IndexStore(tmp_path, client_factory=FakeFactory())
    with indexes.build(make_snapshot(tmp_path, embedding, texts=TEXTS), embedding):
        pass
    return open_with


def search(year):
    return action("keyword_search", query=f"{year} 年基本每股收益", top_k=5)


def read(year):
    def choose(observations):
        hits = observations[-1]["result"]["data"]["hits"]
        hit = next(h for h in hits if str(year) in h["preview"])
        return action("read_context", ref_id=hit["ref_id"])

    return choose


def contexts(observations):
    return [
        o["result"]["data"]["context"]["context_id"]
        for o in observations
        if o["action"]["tool"] == "read_context"
    ]


def finish(decision="answer_ready", *, last_only=False):
    def choose(observations):
        ids = contexts(observations)
        ids = ids[-1:] if last_only else ids
        return action(
            "finish",
            status="insufficient" if decision == "lookup_incomplete" else "sufficient",
            context_ids=ids,
            decision=decision,
        )

    return choose


def test_a_finish_missing_a_named_year_goes_back_once_and_then_completes(engine):
    planner = FinishingPlanner(
        [search(2025), read(2025), finish(), search(2024), read(2024), finish()]
    )
    with engine() as retriever:
        result = PlannerLoop(planner).run(QUESTION, retriever.tool_session())
    assert result.mode == "agent"
    process = result.process()
    checked = [row for row in process if "finish_check" in row]
    assert len(checked) == 1 and checked[0]["finish_check"] == dict(missing_years=[2024])
    assert "result" not in checked[0]  # The first finish never ran.
    assert process[-1]["action"]["tool"] == "finish" and "result" in process[-1]
    seen = planner.calls[3]["observations"][-1]
    assert seen["action"]["tool"] == "finish_check"
    assert seen["result"]["data"] == dict(missing_years=[2024], note=FINISH_CHECK_NOTE)
    marks = [row.get("finish_check") for row in result.trace() if row["stage"] == "agent_plan"]
    assert marks == [None, None, "retry", None, None, None]
    # The planner's view shows the gap, the attempted finish with request-local handles.
    history = planner.calls[3]["observations"]
    view = PlannerHandles(history).project(planning_view(history))
    assert view[-1]["data"]["missing_years"] == [2024]
    assert view[-1]["action"]["arguments"]["context_ids"] == ["C1"]


def test_a_second_finish_with_the_same_gap_falls_back(engine):
    planner = FinishingPlanner([search(2025), read(2025), finish(), finish()])
    with engine() as retriever:
        with pytest.raises(AgentError, match="^AGENT_LOOKUP_INCOMPLETE$") as caught:
            PlannerLoop(planner).run(QUESTION, retriever.tool_session())
    marks = [
        row.get("finish_check") for row in caught.value.trace() if row["stage"] == "agent_plan"
    ]
    assert marks[-2:] == ["retry", "incomplete"]
    with engine() as retriever:
        planner = FinishingPlanner([search(2025), read(2025), finish(), finish()])
        result = PlannerLoop(planner).run(
            QUESTION,
            retriever.tool_session(),
            fallback=lambda q: dict(corpus_id=retriever.tool_session().corpus_id, catalog=[]),
        )
    assert result.mode == "fallback"


def test_the_forced_finish_phase_has_no_second_round(engine):
    planner = FinishingPlanner([search(2025), read(2025), finish()])
    limits = AgentLimits(max_steps=3)
    with engine() as retriever:
        with pytest.raises(AgentError, match="^AGENT_LOOKUP_INCOMPLETE$"):
            PlannerLoop(planner, limits=limits).run(QUESTION, retriever.tool_session())
    assert planner.calls[-1].get("finish_only")


@pytest.mark.parametrize("case", ["source_gap", "off"])
def test_a_source_gap_or_the_check_off_finishes_as_before(engine, case):
    decision = "source_gap" if case == "source_gap" else "answer_ready"
    planner = ScriptPlanner([search(2025), read(2025), finish(decision)])
    with engine("on" if case == "source_gap" else "off") as retriever:
        result = PlannerLoop(planner).run(QUESTION, retriever.tool_session())
    assert result.mode == "agent"
    assert not any("finish_check" in row for row in result.process())


def test_the_check_reads_only_the_selected_texts(engine):
    # Both years were read, but the finish selects only the 2025 text.
    planner = FinishingPlanner(
        [search(2025), read(2025), search(2024), read(2024), finish(last_only=True), finish()]
    )
    with engine() as retriever:
        result = PlannerLoop(planner).run(QUESTION, retriever.tool_session())
    checked = [row for row in result.process() if "finish_check" in row]
    assert checked[0]["finish_check"] == dict(missing_years=[2025])
    assert result.mode == "agent"


def test_the_sent_back_finish_shows_in_the_process_view(engine):
    from kb_agent.qa.process import tool_step

    planner = FinishingPlanner(
        [search(2025), read(2025), finish(), search(2024), read(2024), finish()]
    )
    with engine() as retriever:
        result = PlannerLoop(planner).run(QUESTION, retriever.tool_session())
    step = tool_step(next(row for row in result.process() if "finish_check" in row))
    assert step["finish_check"] == dict(missing_years=[2024]) and "result" not in step
    assert step["elapsed_ms"] == 0 and step["action"]["tool"] == "finish"
