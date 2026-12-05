"""#86 step 1: fixed calculations over figures the evidence gives, with their formulas."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kb_agent.grounding.calculator import CalculationError, calculate
from kb_agent.grounding.number_check import check_answer

# Self-made figures in the shape of a filing's key-figures table.
SOURCE = (
    "营业收入为人民币 16,883,810.25 万元，上年为 14,769,360.50 万元；其中境外 4,221,000.00 万元。"
)
EPS = "基本每股收益（元/股） 1.546 1.297 19.20%"


def test_yoy_share_diff_and_sum_with_their_formulas():
    yoy = calculate("yoy", [("16,883,810.25万元", SOURCE), ("14,769,360.50万元", SOURCE)])
    assert yoy.result == "14.32%"
    assert (
        yoy.formula == "(16,883,810.25万元 − 14,769,360.50万元) ÷ 14,769,360.50万元 × 100% = 14.32%"
    )
    share = calculate("share", [("4,221,000.00万元", SOURCE), ("16,883,810.25万元", SOURCE)])
    assert share.result == "25.00%"
    diff = calculate("diff", [("16,883,810.25万元", SOURCE), ("14,769,360.50万元", SOURCE)])
    assert diff.result == "2,114,449.75万元" and diff.formula.endswith("= 2,114,449.75万元")
    total = calculate("sum", [("16,883,810.25万元", SOURCE), ("4,221,000.00万元", SOURCE)])
    assert total.result == "21,104,810.25万元"
    assert calculate("diff", [("1.546", EPS), ("1.297", EPS)]).result == "0.249"


def test_money_in_other_units_is_compared_in_yuan_and_given_in_the_first_unit():
    yuan = "上年营业收入 147,693,605,000.00 元"
    diff = calculate("diff", [("16,883,810.25万元", SOURCE), ("147,693,605,000.00元", yuan)])
    assert diff.result == "2,114,449.75万元"
    # A cited figure may be written in another money unit, as the number check allows.
    assert calculate("yoy", [("1,688.38亿元", SOURCE), ("1,476.94亿元", SOURCE)]).result == "14.32%"


def test_percentages_differ_in_percentage_points():
    source = "毛利率 25.18%，上年 24.90%"
    assert calculate("diff", [("25.18%", source), ("24.90%", source)]).result == "0.28个百分点"


@pytest.mark.parametrize(
    ("op", "inputs", "code"),
    [
        ("yoy", [("9,999万元", SOURCE), ("14,769,360.50万元", SOURCE)], "CALC_NOT_IN_SOURCE"),
        ("diff", [("19.20%", EPS), ("1.297", EPS)], "CALC_UNITS"),
        ("share", [("4,221,000.00万元", SOURCE), ("0万元", "其他 0 万元")], "CALC_ZERO"),
        ("median", [("1.546", EPS), ("1.297", EPS)], "CALC_INVALID"),
        ("yoy", [("1.546", EPS)], "CALC_INVALID"),
        ("diff", [("1.546 和 1.297", EPS), ("1.297", EPS)], "CALC_INVALID"),
    ],
)
def test_bad_inputs_are_refused_with_a_reason(op, inputs, code):
    with pytest.raises(CalculationError) as caught:
        calculate(op, inputs)
    assert caught.value.code == code


def test_a_calculated_figure_is_one_the_number_check_can_redo():
    # #29: a claim stating the result with its inputs cited is "derived", not "missing".
    diff = calculate("diff", [("16,883,810.25万元", SOURCE), ("14,769,360.50万元", SOURCE)])
    claim = f"营业收入 16,883,810.25万元，比上年 14,769,360.50万元多 {diff.result}。"
    [labels] = check_answer([(claim, [SOURCE])])
    assert dict(labels)[diff.result] != "missing"
