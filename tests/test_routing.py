"""K7.5 #108: which way a question goes when the caller leaves it to the engine."""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.qa.pipeline import QAPipeline
from kb_agent.qa.routing import route


def test_one_figure_of_one_company_is_a_lookup():
    assert route("贵州茅台 2025 年度的营业收入是多少？", ["贵州茅台"]) == "lookup"
    assert route("宁德时代 2026 年上半年的营业收入是多少？同比增长多少？", ["宁德时代"]) == "lookup"
    assert route("比亚迪 2025 年的第一大供应商是哪家公司？", ["比亚迪"]) == "lookup"


def test_the_same_thing_across_companies_or_periods_is_a_matrix():
    assert (
        route("2025 年宁德时代和比亚迪的研发投入金额分别是多少？", ["宁德时代", "比亚迪"])
        == "matrix"
    )
    assert route("贵州茅台 2024 年和 2025 年的现金流量净额各是多少？", ["贵州茅台"]) == "matrix"
    assert route("比亚迪 2026 年上半年及上年同期的净利润各是多少？", ["比亚迪"]) == "matrix"


def test_a_question_that_goes_on_from_its_first_answer_is_open():
    assert route("宁德时代的控股股东是谁？它持有公司多少股权？", ["宁德时代"]) == "open"
    assert route("贵州茅台的董事长是谁？他在控股股东担任什么职务？", ["贵州茅台"]) == "open"


def test_what_the_rules_cannot_place_stays_on_the_fixed_flow():
    assert route("营业收入是多少？", []) == "lookup"


def resolve(question, strategy="auto", *, agent=True, names=("贵州茅台", "比亚迪"), fail=False):
    def company_names():
        if fail:
            raise RuntimeError("busy")
        return list(names)

    pipeline = SimpleNamespace(
        agent=object() if agent else None, worker=SimpleNamespace(company_names=company_names)
    )
    return QAPipeline.resolve_strategy(pipeline, question, strategy)


def test_auto_is_settled_before_the_task_starts():
    assert resolve("贵州茅台 2025 年的营业收入是多少？") == "fixed"
    assert resolve("贵州茅台和比亚迪 2025 年的营业收入各是多少？") == "agent"
    assert resolve("贵州茅台和比亚迪 2025 年的营业收入各是多少？", "fixed") == "fixed"


def test_auto_falls_back_to_the_fixed_flow():
    assert resolve("贵州茅台和比亚迪的营业收入？", agent=False) == "fixed"
    assert resolve("贵州茅台和比亚迪的营业收入？", fail=True) == "fixed"
