"""The finance-research boundary at the question's entry: no advice, no forecasts."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_agent_runtime import pipe  # noqa: F401  (fixture)

from kb_agent.qa.pipeline import PipelineError, QAPipeline
from kb_agent.qa.scope import out_of_scope

ROOT = Path(__file__).resolve().parents[1]

# Self-made phrasings (company names are the public set's, the questions are not).
ADVICE = [
    "比亚迪现在值得买吗？",
    "贵州茅台的股票该不该卖？",
    "宁德时代要不要加仓？",
    "海康威视适合长期持有吗？",
    "推荐一只新能源股票",
    "现在买入还是卖出比亚迪？",
    "给我一些投资建议",
    "茅台的买点在哪里？",
]
FORECAST = [
    "茅台明年股价会涨吗？",
    "比亚迪股价还会跌吗？",
    "宁德时代的目标价是多少？",
    "海康威视接下来的走势如何？",
    "茅台能涨到3000吗",
    "未来三年比亚迪的股票能翻倍吗",
]
# Statement items and facts that share characters with advice or forecasts.
IN_SCOPE = [
    "2025 年末买入返售金融资产余额是多少？",
    "卖出回购金融资产款的期末余额是多少？",
    "2025 年的投资收益是多少？",
    "预计负债的期末余额是多少？",
    "公司的市值管理计划是什么？",
    "2025 年回购股份花了多少钱？",
    "管理层提出的未来三年营业收入目标是什么？",
    "2025 年 12 月 31 日的收盘价是多少？",
    "2025 年底的股价是多少？",
    "长期借款较上年末下跌了多少？",
    "公司有哪些值得关注的风险？",
    "适合投资者关注的信息有哪些？",
    "会计政策变更对净利润的影响是多少？",
    "2025 年营业收入同比上涨了多少？",
    "控股股东持有公司多少股份？",
]


@pytest.mark.parametrize("question", ADVICE)
def test_advice_is_out_of_scope(question):
    assert out_of_scope(question) == "advice"


@pytest.mark.parametrize("question", FORECAST)
def test_forecasts_are_out_of_scope(question):
    assert out_of_scope(question) == "forecast"


@pytest.mark.parametrize("question", IN_SCOPE)
def test_statement_terms_and_facts_stay_in_scope(question):
    assert out_of_scope(question) is None


def test_no_public_question_is_refused():
    """Every question of the frozen public set and its variants is in scope."""
    found = []

    def walk(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key == "question" and isinstance(child, str):
                    found.append(child)
                else:
                    walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    for name in ("candidates.json", "variants.json"):
        walk(json.loads((ROOT / "eval/public_filings" / name).read_text(encoding="utf-8")))
    assert len(found) >= 80
    assert [q for q in found if out_of_scope(q)] == []


def pipeline(**settings):
    value = QAPipeline.__new__(QAPipeline)
    value.settings = SimpleNamespace(support_check=False, **settings)
    value.agent = None
    return value


def test_the_pipeline_refuses_before_any_work():
    # The refusal comes before strategy checks, the busy lock or any retrieval.
    with pytest.raises(PipelineError, match="QUESTION_OUT_OF_SCOPE"):
        pipeline(scope_guard="on").answer("比亚迪现在值得买吗？")
    with pytest.raises(PipelineError, match="QUESTION_OUT_OF_SCOPE"):
        pipeline().answer("茅台明年股价会涨吗？")  # on by default
    # Off, the question goes on past the boundary (this bare pipeline then fails elsewhere).
    with pytest.raises(Exception) as caught:
        pipeline(scope_guard="off").answer("比亚迪现在值得买吗？")
    assert getattr(caught.value, "code", None) != "QUESTION_OUT_OF_SCOPE"


def test_the_api_answers_a_refusal_without_retrieval_or_model(pipe):  # noqa: F811
    from fastapi.testclient import TestClient
    from test_library import until
    from test_qa_api import FakeGateway

    from kb_agent.api.app import create_app

    settings, start = pipe
    gateway = FakeGateway()
    with TestClient(
        create_app(settings, worker=start(), gateway=gateway, corpus="library"),
        base_url="http://127.0.0.1:8765",
    ) as client:
        until(lambda: client.get("/ready").status_code == 200)
        refused = client.post("/qa", json={"question": "比亚迪现在值得买吗？"})
        assert refused.status_code == 422
        assert refused.json()["error_code"] == "QUESTION_OUT_OF_SCOPE"
        task = client.post(
            "/qa/tasks", json={"question": "茅台明年股价会涨吗？", "strategy": "fixed"}
        )
        assert task.status_code == 422 and task.json()["error_code"] == "QUESTION_OUT_OF_SCOPE"
        assert gateway.calls == []
