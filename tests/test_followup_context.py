"""Focused retrieval preserves original questions without borrowing old answers."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kb_agent.grounding.followup_context import QUESTION_LABEL, TOPIC_LABEL, focused_query
from kb_agent.qa.conversation_context import ConversationContext
from kb_agent.qa.pipeline import QAPipeline


def test_referential_query_depends_on_the_original_question_object():
    followup = "它要满足哪些条件才能借出？"
    for code in ("ZX-41", "ZX-14"):
        original = f"{code}由谁登记，最多能借多久？"
        assert focused_query(followup, recent_questions=[original]) == (
            followup + QUESTION_LABEL + original
        )


@pytest.mark.parametrize(
    "question",
    [
        "改问灰册档案，需要谁批准？",
        "换成白杨室，谁确认预约？",
        "现在问南馆访客，凭条多久失效？",
        "不再讨论旧方案，改谈新方案的条件。",
        "更正：这次只问新流程的限制。",
        "请换成复修工单，多记录什么？",
        "它和ZX-14有什么区别？",
        "这份灰册档案可以带走吗？",
    ],
)
def test_explicit_current_subject_or_correction_does_not_add_old_questions(question):
    assert (
        focused_query(
            question,
            topic="灰册档案",
            recent_questions=["ZX-41如何借出？", "旧方案由谁批准？"],
        )
        == question
    )


def test_standalone_question_does_not_pull_in_history_or_topic():
    question = "请介绍设备借用登记流程。"
    assert (
        focused_query(question, topic="旧项目", recent_questions=["旧项目有什么限制？"]) == question
    )


@pytest.mark.parametrize(
    "question",
    [
        "它们的适用条件相同吗？",
        "该设备有哪些限制？",
        "这个需要谁确认？",
        "前者能带走吗？",
        "后者是什么状态？",
        "上述要求适用于哪些情况？",
        "其中附件还没到，能凭承诺先通过吗？",
        "那还需要做什么？",
        "那么谁负责核对？",
        "还有哪些限制？",
    ],
)
def test_reference_and_ellipsis_markers_carry_only_the_latest_explicit_question(question):
    latest = "样品流转记录什么，由谁登记？"
    assert (
        focused_query(question, topic="过时主题", recent_questions=["旧对象由谁登记？", latest])
        == question + QUESTION_LABEL + latest
    )


@pytest.mark.parametrize(
    "question",
    [
        "这几个分别有哪些要求？",
        "那几个有哪些区别？",
        "这几项还需要补充什么？",
        "那几份覆盖相同的指标吗？",
        "这几种各自适用什么情况？",
        "这几份年报分别有什么范围限制？",
    ],
)
def test_plural_followup_retains_the_complete_original_group(question):
    original = "青册年报、蓝册年报和白册年报分别覆盖哪些自编指标？"
    assert (
        focused_query(question, topic="旧项目", recent_questions=["旧项目由谁登记？", original])
        == question + QUESTION_LABEL + original
    )


def test_plural_reference_chain_skips_intermediate_questions_to_the_original_group():
    original = "设备甲、设备乙和设备丙分别有哪些试用条件？"
    followup = "这几项还需要谁确认？"
    assert (
        focused_query(
            followup,
            topic="旧项目",
            recent_questions=[
                original,
                "这几个都需要预约吗？",
                "那几台多久复检？",
                "这几种可以外借吗？",
            ],
        )
        == followup + QUESTION_LABEL + original
    )


@pytest.mark.parametrize(
    "question", ["现在改问新流程，这几项由谁确认？", "这几个与 ZX-99 有什么不同？"]
)
def test_plural_reference_does_not_override_an_explicit_switch_or_current_code(question):
    assert (
        focused_query(question, topic="旧项目", recent_questions=["设备甲和设备乙有哪些要求？"])
        == question
    )


def test_plural_reference_without_history_uses_only_the_topic_and_keeps_anchor_bounds():
    question = "这几项有哪些限制？"
    assert focused_query(question) == question
    assert (
        focused_query(question, topic="设备甲和设备乙") == question + TOPIC_LABEL + "设备甲和设备乙"
    )
    anchor = "设备甲与设备乙" + "自编条件" * 230
    anchor += "甲" * (1000 - len(question) - len(QUESTION_LABEL) - len(anchor))
    result = focused_query(question, topic="旧项目", recent_questions=[anchor])
    assert len(result) == 1000 and result == question + QUESTION_LABEL + anchor
    assert focused_query(question, topic="旧项目", recent_questions=[anchor + "乙"]) == question


def test_plural_time_period_question_does_not_inherit_unrelated_entities():
    question = "这几个月的公开趋势是什么？"
    assert (
        focused_query(
            question, topic="设备借用", recent_questions=["设备甲和设备乙有哪些试用要求？"]
        )
        == question
    )


def test_pipeline_query_uses_only_consulted_questions_to_recover_the_plural_group():
    original = "设备甲、设备乙和设备丙分别有哪些试用条件？"
    context = object.__new__(ConversationContext)
    context.data = dict(topic="旧对象：OLD-ANSWER-9999", consulted_run_ids=["original", "plural"])
    context.runs = {
        "original": dict(question=original),
        "plural": dict(question="这几台可以外借吗？"),
        "unconsulted": dict(question="UNCONSULTED-QUESTION：另一个项目由谁批准？"),
    }
    question = "这几个要满足哪些条件？"
    result = QAPipeline._retrieval_question(question, SimpleNamespace(memory=context))
    assert result == question + QUESTION_LABEL + original
    assert "UNCONSULTED-QUESTION" not in result and "OLD-ANSWER-9999" not in result


def test_short_pronoun_chain_keeps_original_subject_instead_of_stale_topic():
    original = "ZX-41由谁登记？"
    result = focused_query(
        "它能借多久？",
        topic="ZX-14",
        recent_questions=[original, "它需要哪些附件？", "那怎么核对？"],
    )
    assert result == "它能借多久？" + QUESTION_LABEL + original
    assert "ZX-14" not in result


def test_original_anchor_can_precede_the_latest_three_questions():
    original = "ZX-41由谁登记？"
    questions = [original, "它需要附件吗？", "它多久送检？", "那谁核对？", "还有哪些限制？"]
    assert focused_query("它能借多久？", topic="旧主题", recent_questions=questions) == (
        "它能借多久？" + QUESTION_LABEL + original
    )


def test_lookup_preserves_only_the_latest_six_authorized_questions():
    original = "ZX-41由谁登记？"
    questions = ["旧设备由谁登记？", original] + ["它要满足哪些条件？"] * 5
    assert focused_query("它能借多久？", recent_questions=questions) == (
        "它能借多久？" + QUESTION_LABEL + original
    )
    assert focused_query("它能借多久？", recent_questions=[original] + ["它呢？"] * 6) == (
        "它能借多久？" + QUESTION_LABEL + "它呢？"
    )


def test_history_lookup_does_not_consume_an_arbitrary_generator():
    with pytest.raises(ValueError):
        focused_query("它能借多久？", recent_questions=("自编原问题？" for _ in range(10)))


@pytest.mark.parametrize("label", ["v1", "v2", "Q3"])
def test_version_or_quarter_label_does_not_replace_referenced_object(label):
    question = f"它的 {label} 版本有什么条件？"
    original = "自编设备由谁登记？"
    assert (
        focused_query(question, recent_questions=[original]) == question + QUESTION_LABEL + original
    )


def test_dual_objects_are_retained_without_choosing_by_topic_or_order():
    previous = "ZX-41和ZX-14分别多久送检？"
    result = focused_query("它能借多久？", topic="ZX-41", recent_questions=[previous])
    assert result == "它能借多久？" + QUESTION_LABEL + previous
    assert "ZX-41和ZX-14" in result


def test_topic_is_used_only_without_an_explicit_original_question():
    question = "它能带走吗？"
    assert focused_query(question, topic="蓝册档案", recent_questions=["它要登记什么？"]) == (
        question + TOPIC_LABEL + "蓝册档案"
    )
    assert focused_query(question, recent_questions=["它要登记什么？", "那谁批准？"]) == (
        question + QUESTION_LABEL + "那谁批准？"
    )
    assert focused_query(question) == question


def test_oversized_selected_question_does_not_fall_back_to_conflicting_topic():
    question = "它能借多久？"
    assert (
        focused_query(
            question, topic="旧对象", recent_questions=["最新设备的完整原问题" + "甲" * 1000]
        )
        == question
    )


def test_complete_anchor_fits_at_exact_limit_and_is_not_truncated_over_limit():
    question = "它有哪些限制？"
    anchor = "设备甲" + "乙" * (1000 - len(question) - len(QUESTION_LABEL) - 3)
    result = focused_query(question, recent_questions=[anchor])
    assert len(result) == 1000 and result.endswith(anchor)
    assert focused_query(question, recent_questions=[anchor + "丙"]) == question


def test_current_text_and_input_questions_are_unchanged():
    question = "  它有哪些限制？\n"
    previous = ["自编设备原问题？", "它多久复检？"]
    before = previous.copy()
    assert focused_query(question, recent_questions=previous) == (
        question + QUESTION_LABEL + previous[0]
    )
    assert previous == before


def test_business_state_change_is_not_mistaken_for_subject_switch():
    question = "它的状态改为正常前需核对什么？"
    previous = "早班交接的异常如何记录？"
    assert (
        focused_query(question, recent_questions=[previous]) == question + QUESTION_LABEL + previous
    )


def test_long_current_question_is_never_truncated():
    question = "它" + "甲" * 999
    assert focused_query(question, topic="设备甲") == question
    with pytest.raises(ValueError):
        focused_query(question + "乙", topic="设备甲")


def test_a_question_naming_no_company_after_one_that_did_carries_the_latest_that_named_one():
    # #10, the c09 trial: t2 and t3 name no company; t3 must not anchor on t2.
    def names(text):
        return any(name in text for name in ("宁德时代", "比亚迪"))

    first = "2025 年宁德时代前五名客户合计销售金额是多少？"
    for question in ("第一大客户是哪家？", "前五名供应商呢？"):
        assert focused_query(
            question, recent_questions=[first, "第一大客户是哪家？"], names=names
        ) == (question + QUESTION_LABEL + first)
    # A question naming a company stands on its own, even as a 呢 follow-up: carrying the
    # previous question would put its company in the retrieval scope too (c06 "比亚迪同期呢？").
    for question in ("比亚迪的前五名供应商是谁？", "比亚迪同期呢？"):
        assert focused_query(question, recent_questions=[first], names=names) == question
    # Without names nothing changes: a bare 呢 follow-up carries the previous question.
    assert focused_query("比亚迪同期呢？", recent_questions=[first]) == (
        "比亚迪同期呢？" + QUESTION_LABEL + first
    )
    assert focused_query("第一大客户是哪家？", recent_questions=[first]) == "第一大客户是哪家？"
    # No earlier question named a company: nothing to carry.
    assert focused_query(
        "请介绍设备借用登记流程。", recent_questions=["旧项目有什么限制？"], names=names
    ) == ("请介绍设备借用登记流程。")


def test_a_bare_ne_question_is_a_follow_up():
    first = "2025 年宁德时代前五名客户合计销售金额是多少？"
    assert focused_query("前五名供应商呢？", recent_questions=[first]) == (
        "前五名供应商呢？" + QUESTION_LABEL + first
    )
