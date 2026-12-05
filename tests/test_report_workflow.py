"""K7 (#44) step 1: the briefing graph reviews, rewrites, resumes and waits for a person."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kb_agent.llm.gateway import GatewayError
from kb_agent.workflows import report
from kb_agent.workflows.report import ReportError, ReportWorkflow

# Self-made figures; no real issuer.
CITED = [dict(evidence_id="E1.S1", supporting_quote="营业收入55亿元")]


def claim(text, **marks):
    return dict(text=text, kind="fact", evidence_ids=["E1.S1"], citations=CITED, **marks)


def answer(*claims, missing=()):
    return dict(status="supported", claims=list(claims), missing_info=list(missing))


class Engine:
    """Answers by section; ``first`` replaces a section's first answer, ``fail`` raises once."""

    def __init__(self, first=None, fail=None):
        self.questions, self.first, self.fail = [], dict(first or {}), set(fail or ())

    def write(self, question):
        self.questions.append(question)
        for key, _, ask in report.SECTIONS:
            if ask in question:
                if key in self.fail:
                    self.fail.discard(key)
                    raise RuntimeError("model unavailable")
                if key in self.first:
                    return self.first.pop(key)
                return answer(claim(f"{key}句子。"))
        raise AssertionError(question)


def test_a_sent_back_sentence_is_rewritten_once_with_the_reasons(tmp_path):
    bad = answer(
        claim("营业收入55亿元。"),
        claim("增长40%。", unsupported_figures=["40%"]),
        dict(text="无出处的句子。", kind="fact", evidence_ids=[], citations=[]),
    )
    engine = Engine(first=dict(revenue=bad))
    with ReportWorkflow(engine, tmp_path / "cp.sqlite") as flow:
        waiting = flow.start("r1", "自编公司", 2025)
        assert waiting["state"] == "awaiting_review"
        assert [s["id"] for s in waiting["review"]["sections"]] == [
            k for k, _, _ in report.SECTIONS
        ]
        # Revenue was asked twice: the rewrite carries the reasons, not the rejected figures.
        revenue = [q for q in engine.questions if "营业收入" in q]
        assert len(revenue) == 2 and "40%" not in revenue[1]
        assert "数字在所引原文里找不到" in revenue[1] and "没有引用出处" in revenue[1]
        done = flow.review("r1", approved=True, note="可以")
    briefing = done["report"]
    assert done["state"] == "completed" and briefing["status"] == "approved"
    first = briefing["sections"][0]
    assert first["rewrites"] == 1 and first["rejected"] == []
    # The first draft's passing sentence stays; the rewrite adds its own. Each names its run.
    assert [s["text"] for s in first["sentences"]] == ["营业收入55亿元。", "revenue句子。"]
    # Every sentence of the report carries its citations.
    assert all(s["citations"] for sec in briefing["sections"] for s in sec["sentences"])


class StubbornEngine(Engine):
    """The cash section gives the same mismatched figure however often it is asked."""

    def write(self, question):
        if "现金流量" in question:
            self.questions.append(question)
            return answer(claim("现金流1亿元。", figure_mismatches=[dict(check="unit")]))
        return super().write(question)


def test_a_sentence_still_failing_after_the_rewrite_is_left_out_and_listed(tmp_path):
    engine = StubbornEngine()
    with ReportWorkflow(engine, tmp_path / "cp.sqlite") as flow:
        flow.start("r2", "自编公司")
        briefing = flow.review("r2", approved=True)["report"]
    cash = next(s for s in briefing["sections"] if s["id"] == "cash")
    assert sum("现金流量" in q for q in engine.questions) == 2  # one rewrite, then stop
    assert cash["sentences"] == [] and cash["rewrites"] == 1
    assert cash["rejected"] == [dict(text="现金流1亿元。", reasons=["figure_mismatch"])]


def test_a_crash_resumes_at_the_failed_section_without_asking_finished_ones_again(tmp_path):
    engine = Engine(fail={"cash"})
    with ReportWorkflow(engine, tmp_path / "cp.sqlite") as flow:
        with pytest.raises(RuntimeError, match="model unavailable"):
            flow.start("r3", "自编公司", 2025)
        asked = len(engine.questions)  # revenue, profit, and the failed cash question
    # A new process opens the same store and carries on from the cash section.
    with ReportWorkflow(engine, tmp_path / "cp.sqlite") as flow:
        waiting = flow.resume("r3")
        assert waiting["state"] == "awaiting_review"
        assert len(engine.questions) == asked + 2  # cash again, then risk
        assert flow.resume("r3")["state"] == "awaiting_review"  # still waiting, nothing rerun
        assert len(engine.questions) == asked + 2
        done = flow.review("r3", approved=False, note="风险一节太短")
    assert done["report"]["status"] == "returned"
    assert done["report"]["review_note"] == "风险一节太短"
    with ReportWorkflow(engine, tmp_path / "cp.sqlite") as flow:
        assert flow.resume("r3")["report"] == done["report"]


def test_inputs_and_review_answers_are_checked(tmp_path):
    with ReportWorkflow(Engine(), tmp_path / "cp.sqlite") as flow:
        for args, code in (
            (("r4", ""), "REPORT_COMPANY_INVALID"),
            (("r4", "自编公司", 1800), "REPORT_YEAR_INVALID"),
            (("", "自编公司"), "REPORT_ID_INVALID"),
        ):
            with pytest.raises(ReportError, match=code):
                flow.start(*args)
        with pytest.raises(ReportError, match="REPORT_NOT_FOUND"):
            flow.resume("missing")
        flow.start("r4", "自编公司")
        with pytest.raises(ReportError, match="REPORT_EXISTS"):
            flow.start("r4", "自编公司")
        with pytest.raises(ReportError, match="REPORT_REVIEW_INVALID"):
            flow.review("r4", approved="yes")
        assert flow.review("r4", approved=True)["state"] == "completed"
        with pytest.raises(ReportError, match="REPORT_NOT_AWAITING_REVIEW"):
            flow.review("r4", approved=True)


def test_the_pipeline_engine_asks_the_fixed_flow():
    calls = []

    class Pipeline:
        def answer(self, question, *, strategy):
            calls.append((question, strategy))
            return answer(claim("句子。"))

    assert report.PipelineEngine(Pipeline()).write("问题？")["status"] == "supported"
    assert calls == [("问题？", "fixed")]


def plan_reply(sections, finish="stop"):
    content = json.dumps(dict(sections=sections), ensure_ascii=False)
    return dict(choices=[dict(finish_reason=finish, message=dict(content=content))])


OUTLINE = [
    dict(id="dividend", title="分红", ask="现金分红方案是什么"),
    dict(id="cash", title="现金流", ask="经营活动产生的现金流量净额是多少"),
    dict(id="risk", title="风险", ask="年度报告提示了哪些主要风险？"),
]


def test_an_outline_passes_only_its_checks():
    sections, reason = report.parse_plan(plan_reply(OUTLINE))
    assert reason is None and sections[2]["ask"] == "年度报告提示了哪些主要风险"
    for change, why in (
        (dict(ask="现在是否值得买入"), "advice"),
        (dict(title="目标价"), "advice"),
        (dict(ask="2024年分红多少"), "figures"),
        (dict(id="Cash"), "malformed"),
        (dict(id="cash"), "malformed"),  # the same id twice
    ):
        bad = [dict(OUTLINE[0], **change), *OUTLINE[1:]]
        assert report.parse_plan(plan_reply(bad)) == (None, why)
    assert report.parse_plan(plan_reply(OUTLINE[:2])) == (None, "malformed")
    assert report.parse_plan(plan_reply(OUTLINE, finish="length")) == (None, "truncated")
    payload = report.plan_payload("自编公司", 2025, "分红与现金流", "m")
    assert json.loads(payload["messages"][1]["content"]) == dict(
        company="自编公司", year=2025, topic="分红与现金流"
    )


class PlanningEngine(Engine):
    model = "m"

    def __init__(self, reply=None, error=None):
        super().__init__()
        self.reply, self.error, self.payloads = reply, error, []

    def plan(self, payload):
        self.payloads.append(payload)
        if self.error:
            raise GatewayError(self.error)
        return self.reply

    def write(self, question):
        self.questions.append(question)
        return answer(claim("句子。"))


def test_a_topic_takes_the_models_outline_and_falls_back_to_the_fixed_one(tmp_path):
    engine = PlanningEngine(plan_reply(OUTLINE))
    with ReportWorkflow(engine, tmp_path / "cp.sqlite") as flow:
        waiting = flow.start("p1", "自编公司", 2025, topic="分红与现金流")
        assert [s["id"] for s in waiting["review"]["sections"]] == ["dividend", "cash", "risk"]
        assert engine.questions[0] == "自编公司2025年现金分红方案是什么？"
        briefing = flow.review("p1", approved=True)["report"]
        assert briefing["plan"] == dict(
            version=report.PLAN_VERSION, source="model", reason=None, model_calls=[]
        )
        assert briefing["topic"] == "分红与现金流"
        down = PlanningEngine(error="LLM_TIMEOUT")
    with ReportWorkflow(down, tmp_path / "cp2.sqlite") as flow:
        flow.start("p2", "自编公司", topic="分红")
        briefing = flow.review("p2", approved=True)["report"]
    assert (
        briefing["plan"]["source"] == "fixed"
        and briefing["plan"]["reason"] == "unavailable:LLM_TIMEOUT"
    )
    assert [s["id"] for s in briefing["sections"]] == [k for k, _, _ in report.SECTIONS]
    advice = PlanningEngine(plan_reply([dict(OUTLINE[0], ask="是否值得投资"), *OUTLINE[1:]]))
    with ReportWorkflow(advice, tmp_path / "cp3.sqlite") as flow:
        flow.start("p3", "自编公司", topic="投资价值")
        assert flow.review("p3", approved=True)["report"]["plan"]["reason"] == "advice"
    # Without a topic no outline request is sent at all.
    quiet = PlanningEngine(plan_reply(OUTLINE))
    with ReportWorkflow(quiet, tmp_path / "cp4.sqlite") as flow:
        flow.start("p4", "自编公司")
    assert quiet.payloads == []


def test_the_outline_can_be_approved_edited_or_returned_before_any_section_is_asked(tmp_path):
    edited = [
        dict(id="revenue", title="营业收入", ask="营业收入是多少，同比变化如何"),
        dict(id="dividend", title="分红", ask="现金分红方案是什么"),
        dict(id="risk", title="风险", ask="年度报告提示了哪些主要风险"),
    ]
    engine = PlanningEngine()
    with ReportWorkflow(engine, tmp_path / "cp.sqlite") as flow:
        paused = flow.start("o1", "自编公司", 2025, review_outline=True)
        assert paused["state"] == "awaiting_outline" and engine.questions == []
        assert [s["id"] for s in paused["review"]["sections"]] == [k for k, _, _ in report.SECTIONS]
        # The final review cannot answer the outline, and a bad outline is refused unchanged.
        with pytest.raises(ReportError, match="REPORT_NOT_AWAITING_REVIEW"):
            flow.review("o1", approved=True)
        with pytest.raises(ReportError, match="REPORT_OUTLINE_INVALID"):
            flow.answer_outline("o1", True, sections=[dict(edited[0], ask="是否值得买入")] * 3)
        assert flow.status("o1")["state"] == "awaiting_outline"
        waiting = flow.answer_outline("o1", True, note="加分红", sections=edited)
        assert waiting["state"] == "awaiting_review"
        assert [q.split("2025年")[1] for q in engine.questions] == [s["ask"] + "？" for s in edited]
        briefing = flow.review("o1", approved=True)["report"]
        assert briefing["plan"]["source"] == "person" and briefing["stage"] == "report"
        assert [s["id"] for s in briefing["sections"]] == ["revenue", "dividend", "risk"]
        with pytest.raises(ReportError, match="REPORT_NOT_AWAITING_OUTLINE"):
            flow.answer_outline("o1", True)
        flow.start("o2", "自编公司", review_outline=True)
        returned = flow.answer_outline("o2", False, note="换个主题")
    assert returned["state"] == "completed"
    assert returned["report"]["status"] == "returned" and returned["report"]["stage"] == "outline"
    assert returned["report"]["sections"] == [] and len(engine.questions) == 3


def test_a_finished_briefing_renders_as_markdown_with_shared_footnotes():
    source = dict(source="自编公司年报.pdf", location="第 5 页")
    cite = dict(evidence_id="E1.S1", supporting_quote="营业收入\n55亿元", source=source)
    other = dict(evidence_id="E2.S1", supporting_quote="净利润8亿元", source=source)
    briefing = dict(
        company="自编公司",
        year=2025,
        topic="经营概况",
        status="approved",
        sections=[
            dict(
                title="营业收入",
                sentences=[
                    dict(text="营业收入55亿元。", citations=[cite, cite]),
                    dict(text="收入与利润都增长。", citations=[cite, other]),
                ],
                missing_info=["未披露分产品收入"],
                rejected=[dict(text="增长40%。", reasons=["unsupported_figure"])],
            ),
            dict(title="风险", sentences=[], missing_info=[], rejected=[]),
        ],
    )
    text = report.render_markdown(briefing)
    assert text.startswith("# 自编公司2025年简报：经营概况\n")
    assert report.DISCLAIMER in text
    assert "- 营业收入55亿元。[^1]\n" in text  # the same citation twice is one footnote
    assert "- 收入与利润都增长。[^1][^2]\n" in text
    assert "[^1]: 自编公司年报.pdf，第 5 页：“营业收入 55亿元”" in text
    assert "未采用：增长40%。（数字在所引原文里找不到）" in text
    assert "资料未提供：未披露分产品收入" in text and "（这一节没有能核对的句子）" in text
    returned = report.render_markdown(
        dict(briefing, status="returned", stage="outline", review_note="换主题")
    )
    assert "**状态：提纲已退回：换主题**" in returned


def test_the_outline_call_is_bounded_recorded_and_waits_for_a_free_pipeline():
    import threading
    from types import SimpleNamespace

    from kb_agent.qa.pipeline import PipelineError

    sent = []

    class Gateway:
        def complete_bounded(self, payload, *, token_limit, deadline):
            sent.append((token_limit, deadline > 0))
            metadata = dict(input_tokens=10, output_budget=512, context_tokens=4096)
            return plan_reply(OUTLINE), metadata

    pipeline = SimpleNamespace(
        _busy=threading.Lock(),
        gateway=Gateway(),
        settings=SimpleNamespace(
            context_tokens=4096, llm_timeout_seconds=30, model_alias="m", llm_provider="p"
        ),
    )
    engine = report.PipelineEngine(pipeline)
    assert report.parse_plan(engine.plan(report.plan_payload("自编公司", 2025, "分红", "m")))[0]
    assert sent == [(4096, True)] and not pipeline._busy.locked()
    assert [c["stage"] for c in engine.calls] == ["report_plan"]
    with pipeline._busy:
        with pytest.raises(PipelineError, match="QA_BUSY"):
            engine.plan(report.plan_payload("自编公司", 2025, "分红", "m"))


def test_a_footnote_shows_the_part_of_the_page_that_gives_the_figure():
    page = (
        "某公司2025 年年度报告 6 / 143 "
        + "无关文字。" * 30
        + "营业收入 168,838,102,514.79 元，同比下降。"
        + "其他。" * 20
    )
    shown = report.excerpt(page, "营业收入为168,838,102,514.79元。")
    assert "168,838,102,514.79" in shown and shown.startswith("…") and len(shown) <= 82
    assert report.excerpt(page, "没有数字的句子。").startswith("某公司2025 年年度报告")
    assert report.excerpt("短引文", "句子1234。") == "短引文"


def test_a_comparison_writes_each_section_once_per_company_and_groups_them(tmp_path):
    class CompanyEngine:
        def __init__(self):
            self.questions = []

        def write(self, question):
            self.questions.append(question)
            company = "乙公司" if question.startswith("乙公司") else "甲公司"
            key = next(k for k, _, ask in report.SECTIONS if ask in question)
            if (company, key) == ("乙公司", "cash") and "上一稿" not in question:
                return answer(dict(text="无出处。", kind="fact", evidence_ids=[], citations=[]))
            return answer(claim(f"{company}{key}句子。"))

    engine = CompanyEngine()
    with ReportWorkflow(engine, tmp_path / "cp.sqlite") as flow:
        for peers in (["甲公司"], ["乙", "丙", "丁", "戊"], ["乙公司", " 乙公司"], "乙公司"):
            with pytest.raises(ReportError, match="REPORT_PEERS_INVALID"):
                flow.start("bad", "甲公司", 2025, peers=peers)
        waiting = flow.start("c1", "甲公司", 2025, peers=["乙公司"])
        summary = waiting["review"]["sections"]
        assert [(s["id"], s["company"]) for s in summary] == [
            (key, company) for key, _, _ in report.SECTIONS for company in ("甲公司", "乙公司")
        ]
        # Eight units, and only 乙公司's cash section was rewritten.
        assert len(engine.questions) == 9
        assert [q for q in engine.questions if "上一稿" in q] == [
            next(q for q in engine.questions if q.startswith("乙公司") and "上一稿" in q)
        ]
        done = flow.review("c1", approved=True)
    briefing = done["report"]
    assert briefing["peers"] == ["乙公司"]
    cash = [s for s in briefing["sections"] if s["id"] == "cash"]
    assert [(s["company"], s["rewrites"]) for s in cash] == [("甲公司", 0), ("乙公司", 1)]
    assert cash[1]["sentences"][0]["text"] == "乙公司cash句子。"
    page = report.render_markdown(briefing)
    assert page.startswith("# 甲公司、乙公司2025年对比简报")
    # One heading per section, then one per company under it.
    assert page.count("## 现金流") == 1 and page.count("### 乙公司") == 4
    assert page.index("### 甲公司") < page.index("### 乙公司") < page.index("## 利润")
    # The outline request names the peers only for a comparison.
    payload = report.plan_payload("甲公司", 2025, "分红", "m", peers=["乙公司"])
    assert json.loads(payload["messages"][1]["content"])["peers"] == ["乙公司"]
    assert "peers" not in json.loads(
        report.plan_payload("甲公司", 2025, "分红", "m")["messages"][1]["content"]
    )


def test_a_plan_call_sent_and_then_failed_is_still_counted():
    import threading
    from types import SimpleNamespace

    from kb_agent.llm import calls as model_calls

    class Gateway:
        def complete_bounded(self, payload, *, token_limit, deadline):
            model_calls.mark_submitted()  # the request left; the reply never came
            raise GatewayError("LLM_TIMEOUT")

    pipeline = SimpleNamespace(
        _busy=threading.Lock(),
        gateway=Gateway(),
        settings=SimpleNamespace(
            context_tokens=4096, llm_timeout_seconds=30, model_alias="m", llm_provider="p"
        ),
    )
    engine = report.PipelineEngine(pipeline, stage="supervisor_plan")
    with pytest.raises(GatewayError, match="LLM_TIMEOUT"):
        engine.plan(report.plan_payload("自编公司", 2025, "分红", "m"))
    assert [c["stage"] for c in engine.calls] == ["supervisor_plan"]
    assert not pipeline._busy.locked()


def test_a_comparison_outline_must_not_name_a_company(tmp_path):
    named = [dict(OUTLINE[0], ask="乙公司的现金分红方案是什么"), *OUTLINE[1:]]
    assert report.check_outline(named, ("甲公司", "乙公司")) == (None, "company_named")
    assert report.check_outline(named)[1] is None  # a one-company briefing may name it
    engine = PlanningEngine(plan_reply(named))
    with ReportWorkflow(engine, tmp_path / "cp.sqlite") as flow:
        waiting = flow.start(
            "c1", "甲公司", 2025, topic="分红", review_outline=True, peers=["乙公司"]
        )
        assert waiting["state"] == "awaiting_outline"
        plan = waiting["review"]["plan"]
        assert plan["source"] == "fixed" and plan["reason"] == "company_named"
        assert "对比简报" in engine.payloads[0]["messages"][0]["content"]
        # A person's edited outline takes the same check.
        with pytest.raises(ReportError, match="REPORT_OUTLINE_INVALID"):
            flow.answer_outline("c1", True, sections=named)
        assert flow.compared("c1") == ("甲公司", "乙公司")
    # A one-company request carries no comparison line.
    single = report.plan_payload("甲公司", 2025, "分红", "m")
    assert "对比简报" not in single["messages"][0]["content"]
