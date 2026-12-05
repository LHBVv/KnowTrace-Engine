"""K7 (#44, #91): a finished briefing judged section by section with judge v4."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_quality_review_v2 import gateway

from kb_agent.evaluation import report_eval

SOURCE = dict(source="a/a_2025.pdf", location="第 6 页")


def sentence(text):
    citation = dict(evidence_id="E1.S1", supporting_quote=text, source=SOURCE)
    return dict(text=text, kind="fact", evidence_ids=["E1.S1"], citations=[citation])


REPORT = dict(
    sections=[
        dict(
            id="revenue",
            title="营业收入",
            question="甲公司2025年营业收入是多少？（上一稿有句子被退回：没有引用出处。只写所引原文直接支持的句子。）",
            sentences=[sentence("营业收入 12 亿元。"), sentence("同比增长 9%。")],
            missing_info=[],
            rejected=[dict(text="无出处的一句。", reasons=["no_citation"])],
            rewrites=1,
        ),
        dict(
            id="risk",
            title="风险",
            company="乙公司",
            question="乙公司2025年主要风险？",
            sentences=[],
            missing_info=["年报未单列主要风险"],
            rejected=[],
            rewrites=0,
        ),  # fmt: skip
    ]
)


def test_sections_are_judged_on_their_own_question_and_counted():
    first = report_eval.units(REPORT["sections"][0])
    assert [u["kind"] for u in first] == ["assertion", "assertion", "relevance"]
    # The rewrite round's notes are not part of the question the judge reads.
    assert first[-1]["material"]["question"] == "甲公司2025年营业收入是多少？"
    assert first[0]["material"]["cited"] == [dict(text="营业收入 12 亿元。", **SOURCE)]
    empty = report_eval.units(REPORT["sections"][1])
    assert [u["kind"] for u in empty] == ["relevance"]
    assert empty[0]["material"]["reply"]["status"] == "insufficient"
    replies = [("supported", "有。"), ("unsupported", "原文没有 9%。"), ("direct", "答了。"),
               ("direct", "如实说明没有。")]  # fmt: skip
    recorded, payloads, settings = gateway(replies)
    judgments = report_eval.judge("rep1", REPORT, recorded, settings)
    assert len(payloads) == 4
    assert {j["key"] for j in judgments} == {"rep1/revenue", "rep1/risk@乙公司"}
    summary = report_eval.summarize("rep1", REPORT, judgments)
    assert summary["sentences_supported"] == dict(n=1, of=2)
    assert summary["sections_direct"] == dict(n=2, of=2)
    assert summary["left_out"] == 1 and summary["sentences"] == 2
