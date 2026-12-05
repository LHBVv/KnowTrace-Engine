"""#29 step 1: claim figures against the cited text, without a model (self-authored text)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.grounding.number_check import (
    check_answer,
    check_claim,
    check_periods,
    check_scopes,
    cited_report_year,
    claim_scope,
    figures,
    header_columns,
    mark_mismatches,
    mark_unsupported,
)

QUOTES = [
    "2025 年度，自编公司的营业收入为人民币 16,883,810.25 万元，占比 99.96%。",
    "营业收入 168,838,102,514.79 170,899,152,276.34 -1.21",
]


def test_figures_skip_years_and_ordinals_but_keep_values_and_units():
    found = figures(
        "第2页：2025年营业收入 1,000 万元，2024 年为 900 万元，增长 11.1%，比例 0.5 个百分点"
    )
    assert [f.text for f in found] == ["1,000 万元", "900 万元", "11.1%", "0.5 个百分点"]
    assert found[0].value == 1000.0 and found[0].unit == "万元" and found[2].decimals == 1


def test_each_figure_is_verbatim_converted_sign_or_missing():
    assert check_claim("营业收入为16,883,810.25万元，占99.96%。", QUOTES) == [
        ("16,883,810.25万元", "verbatim"),
        ("99.96%", "verbatim"),
    ]
    # 168,838,102,514.79 元 is 1,688.38 亿元 at two decimals; a decrease is -1.21 in the table.
    assert check_claim("约1,688.38亿元，同比下降1.21%，差额3,908,079,319.94元。", QUOTES) == [
        ("1,688.38亿元", "converted"),
        ("1.21%", "sign"),
        ("3,908,079,319.94元", "missing"),
    ]


def test_percentages_and_counts_are_never_converted_and_columns_stay_apart():
    # 16.88 would be 16,883,810.25 万元 / 1e6, but only money moves between units.
    assert check_claim("占比16.88%。", QUOTES) == [("16.88%", "missing")]
    # Two table columns must not merge into one figure.
    assert check_claim("2024年为170,899,152,276.34元。", QUOTES) == [
        ("170,899,152,276.34元", "verbatim")
    ]


def test_a_figure_wrapped_after_a_thousands_separator_is_joined():
    wrapped = ["营业收入为人民币 16,883,\n810.25 万元"]
    assert check_claim("营业收入16,883,810.25万元", wrapped) == [("16,883,810.25万元", "verbatim")]


def test_the_report_counts_figures_per_strategy_and_names_only_question_ids(tmp_path):
    import importlib.util
    import json

    spec = importlib.util.spec_from_file_location(
        "number_check_report",
        Path(__file__).resolve().parents[1] / "scripts/number_check_report.py",
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    run = tmp_path / "baseline-run"
    run.mkdir()
    claim = dict(
        text="营业收入为16,883,810.25万元，差额3,908,079,319.94元。",
        citations=[dict(supporting_quote=QUOTES[0])],
    )
    report = dict(cases=[dict(case_id="q01", strategy="fixed", result=dict(claims=[claim]))])
    (run / "report.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    counter, claims, missing = script.run_counts(run)["fixed"]
    assert claims == 1 and counter == {"verbatim": 1, "missing": 1} and missing == {"q01"}
    text = script.render([("r", run)], ["全部"])
    assert (
        "| r | fixed | 1 | 2 | 1（50.0%） | 0（0.0%） | 0（0.0%） | 0（0.0%） | 1（50.0%） | q01 |"
        in text
    )
    assert "16,883,810.25" not in text  # No claim or quote text is written.
    # The money figure the quote gives carries 万元 after it, so its unit is checked as well.
    assert "| r | fixed | 1 | 1（100.0%） | 0（0.0%） | 0（0.0%） | — |" in text
    # Every row of a table has as many cells as its header.
    tables, block = [], []
    for line in text.splitlines() + [""]:
        if line.startswith("|"):
            block.append(line.count("|"))
        elif block:
            tables.append(block)
            block = []
    assert len(tables) == 4 and all(len(set(cells)) == 1 for cells in tables)
    # Step 5: no statement title above the cited figure, so its scope is unknown too.
    assert "上方没有报表标题 1" in text
    # Step 4: the cited quote has no period header, so the money figure's period is unknown.
    assert "| r | fixed | 1 | 0（0.0%） | 0（0.0%） | 1（100.0%） |" in text


def test_a_difference_or_change_of_two_supported_figures_counts_as_derived():
    quote = ["净利润 82,320,067,101.68 86,228,146,421.62"]
    answer = [
        ("2025年为82,320,067,101.68元，2024年为86,228,146,421.62元。", quote),
        ("减少约3,908,079,319.94元，约39.08亿元，降幅约4.53%，另有12.5%。", []),
    ]
    assert check_answer(answer)[1] == [
        ("3,908,079,319.94元", "derived"),
        ("39.08亿元", "derived"),
        ("4.53%", "derived"),
        ("12.5%", "missing"),
    ]
    # Inputs come from the answer only: a figure no other claim supports stays missing.
    assert check_answer([("相差3,908,079,319.94元。", quote)]) == [
        [("3,908,079,319.94元", "missing")]
    ]


def test_a_difference_of_two_supported_counts_is_derived_and_a_wrong_one_is_not():
    quote = ["在职员工 968,872 869,622"]
    answer = [("由968,872人降至869,622人。", quote), ("减少99,250人，约548.0亿元。", [])]
    assert check_answer(answer)[1] == [("99,250", "derived"), ("548.0亿元", "missing")]


ROW = (
    "文档（页眉）：自编公司 2025 年年度报告\n表名：合并资产负债表\n单位：千元\n"
    "候选表头（未人工确认）：C2：项目；C5：期末余额；C8：期初余额\n"
    "R3C2：货币资金\nR3C4:R3C6：303,511,993\nR3C7:R3C9：264,306,515"
)


def test_a_table_row_declares_the_unit_of_its_cells():
    from kb_agent.grounding.number_check import check_units

    assert check_units(
        [("货币资金303,511,993千元，约3,035.12亿元，另记303,511,993元。", [ROW])]
    ) == [
        [
            ("303,511,993千元", "unit_ok"),
            ("3,035.12亿元", "unit_ok"),
            ("303,511,993元", "unit_mismatch"),
        ]
    ]
    # Cell coordinates are not values: R3C4 gives no 3 or 4 to match a count against.
    assert check_claim("共3家，4项。", [ROW]) == [("3", "missing"), ("4", "missing")]


def test_on_a_page_the_unit_line_above_a_figure_applies_and_one_below_does_not():
    from kb_agent.grounding.number_check import check_units

    page = "合计派发现金红利 300.01 亿元。\n境外 34,286,113,097.52 37.06%\n单位：亿元"
    assert check_units([("合计约300.01亿元，境外34,286,113,097.52元，误记300.01元。", [page])]) == [
        [
            ("300.01亿元", "unit_ok"),
            ("34,286,113,097.52元", "unit_unknown"),
            ("300.01元", "unit_mismatch"),
        ]
    ]
    # Figures the cited text does not give, and figures that are not money, are left out.
    assert check_units([("差额12.34亿元，占37.06%。", [page])]) == [[]]
    tables = (
        "编制单位：自编公司\n单位：千元 币种：人民币\n货币资金 303,511,993\n"
        "单位：股\n股份总数 1,256,197,800"
    )
    assert check_units([("货币资金303,511,993元，股份1,256,197,800元。", [tables])]) == [
        [("303,511,993元", "unit_mismatch"), ("1,256,197,800元", "unit_unknown")]
    ]


def test_figures_the_cited_text_does_not_give_are_listed_on_their_claim():
    # #29 (A7): the claim stays; its unsupported figures are listed for the reader.
    quote = "营业收入为人民币 16,883,810.25 万元，上年为 14,769,360.50 万元。"
    claims = [
        dict(text="营业收入为16,883,810.25万元。", citations=[dict(supporting_quote=quote)]),
        dict(text="净利润为9,999万元。", citations=[dict(supporting_quote=quote)]),
        dict(
            text="比上年的14,769,360.50万元多2,114,449.75万元。",
            citations=[dict(supporting_quote=quote)],
        ),
    ]
    assert mark_unsupported(claims) == 1
    assert "unsupported_figures" not in claims[0]
    assert claims[1]["unsupported_figures"] == ["9,999万元"]
    assert "unsupported_figures" not in claims[2]  # the difference of two supported figures
    alone = [dict(text="比上年多2,114,449.75万元。", citations=[dict(supporting_quote=quote)])]
    assert mark_unsupported(alone) == 1  # its inputs must be in the answer itself


def test_cited_figures_in_another_unit_or_statement_are_listed_on_their_claim():
    # #29 steps 3 and 5 at answer time: the claim stays, the failed check is named.
    claims = [
        dict(text="货币资金303,511,993元。", citations=[dict(supporting_quote=ROW)]),
        dict(text="货币资金303,511,993千元。", citations=[dict(supporting_quote=ROW)]),
        dict(text="营业收入为 345,678.90 元。", citations=[dict(supporting_quote=STATEMENTS)]),
        dict(
            text="母公司营业收入为 345,678.90 元。", citations=[dict(supporting_quote=STATEMENTS)]
        ),
    ]
    assert mark_mismatches(claims) == 2
    assert claims[0]["figure_mismatches"] == [dict(figure="303,511,993元", check="unit")]
    # An amount per share is not in the table's 千元: 16.14元/股 is never a unit slip.
    per_share = "表名：主要会计数据\n单位：千元\n基本每股收益（元/股） 16.14 11.58"
    eps = dict(text="基本每股收益为16.14元/股。", citations=[dict(supporting_quote=per_share)])
    assert mark_mismatches([eps]) == 0 and "figure_mismatches" not in eps
    assert "figure_mismatches" not in claims[1] and "figure_mismatches" not in claims[3]
    assert claims[2]["figure_mismatches"] == [
        dict(figure="345,678.90 元", check="scope", reason="unstated")
    ]


def test_a_cited_figure_of_another_period_is_listed_with_the_citations_report_year():
    def cite(year):
        return [dict(supporting_quote=KEY_TABLE, metadata=dict(doc_report_year=year))]

    wrong = dict(text="2024年营业收入为174,144,069,958.25元。", citations=cite(2025))
    right = dict(text="2025年营业收入为174,144,069,958.25元。", citations=cite(2025))
    assert mark_mismatches([wrong, right]) == 1
    assert wrong["figure_mismatches"] == [dict(figure="174,144,069,958.25元", check="period")]
    assert "figure_mismatches" not in right
    # A clause comparing two years gives no single period to check against.
    compared = dict(
        text="2025年营业收入较2024年增加，2025年为174,144,069,958.25元（较2024年）。",
        citations=cite(2025),
    )
    both = dict(text="2025年营业收入较2024年的174,144,069,958.25元增长。", citations=cite(2025))
    assert mark_mismatches([both]) == 0 and "figure_mismatches" not in both
    assert mark_mismatches([compared]) == 0
    # Citations of two years' filings give no single report year.
    assert cited_report_year(cite(2025) + cite(2026)) is None
    assert cited_report_year([dict(supporting_quote="x")]) is None


KEY_TABLE = (
    "主要会计数据\n单位：元 币种：人民币\n"
    "主要会计数据 2025年 2024年 本年比上年增减(%) 2023年\n"
    "营业收入 174,144,069,958.25 150,560,330,316.45 15.66 127,553,959,355.97\n"
)
HALF_TABLE = (
    "单位：元\n项目 本报告期 上年同期 本报告期比上年同期增减(%)\n"
    "营业收入 89,000.00 80,000.00 11.25\n"
)


def test_a_change_column_is_one_column_not_two_periods():
    # #29 A9: 本年比上年增减 used to read as 本年 and 上年, so the row never lined up.
    kinds = [
        kind for kind, _ in header_columns("主要会计数据 2025年 2024年 本年比上年增减(%) 2023年")
    ]
    assert kinds == ["period", "period", "change", "period"]


def test_the_period_comes_from_the_column_header_above_the_row():
    def check(text, quote=KEY_TABLE, year=2025):
        return check_periods([(text, [quote], year)])[0]

    assert check("2025年营业收入为174,144,069,958.25元。") == [
        ("174,144,069,958.25元", "period_ok", None)
    ]
    assert check("2024年营业收入为174,144,069,958.25元。")[0][1] == "period_mismatch"
    assert check("2025年营业收入约1,741.44亿元。")[0][1] == "period_ok"  # converted figure
    assert check("2023年为127,553,959,355.97元")[0][1] == "period_ok"  # after the change column
    assert check("营业收入为174,144,069,958.25元。")[0][1:] == ("period_unknown", "no_claim_period")
    # A half-year report: 本报告期 is the report year, 上年同期 the year before.
    assert check("2026年上半年营业收入89,000.00元", HALF_TABLE, 2026)[0][1] == "period_ok"
    assert check("2025年同期为80,000.00元", HALF_TABLE, 2026)[0][1] == "period_ok"
    assert check("2026年上半年营业收入80,000.00元", HALF_TABLE, 2026)[0][1] == "period_mismatch"
    assert check("2026年上半年营业收入89,000.00元", HALF_TABLE, None)[0][1:] == (
        "period_unknown",
        "no_report_year",
    )


def test_unknown_periods_say_why_and_percentages_are_left_out():
    no_header = "营业收入 174,144,069,958.25 150,560,330,316.45\n"
    assert check_periods([("2025年为174,144,069,958.25元", [no_header], 2025)])[0][0][1:] == (
        "period_unknown",
        "no_header",
    )
    short = "项目 2025年 2024年\n营业收入 174,144,069,958.25 150,560,330,316.45 15.66\n"
    assert check_periods([("2025年为174,144,069,958.25元", [short], 2025)])[0][0][1:] == (
        "period_unknown",
        "count_differs",
    )
    assert check_periods([("2025年增长15.66%", [KEY_TABLE], 2025)]) == [[]]


def test_months_days_and_month_ranges_are_dates_not_values():
    # #29: the 6 of "上半年（1－6月）" was checked like an amount until step 4 caught it.
    assert [f.text for f in figures("2026年上半年（1－6月）营业收入为90,703,260,964.48元。")] == [
        "90,703,260,964.48元"
    ]
    assert [f.text for f in figures("截至2025年12月31日，员工3,000名；1至6月销量12万辆")] == [
        "3,000",
        "12万",
    ]


# Step 5: a self-made page with the group's and the parent company's income statements.
STATEMENTS = "\n".join(
    [
        "合并利润表",
        "项目 2025年度 2024年度",
        "营业收入 1,234,567.89 1,111,111.11",
        "母公司利润表",
        "项目 2025年度 2024年度",
        "营业收入 345,678.90 333,333.33",
    ]
)


def test_the_scope_comes_from_the_statement_title_above_the_row():
    [[(_, label, reason)]] = check_scopes([("合并营业收入为 1,234,567.89 元。", [STATEMENTS])])
    assert (label, reason) == ("scope_ok", None)
    [[(_, label, _)]] = check_scopes([("母公司营业收入为 1,234,567.89 元。", [STATEMENTS])])
    assert label == "scope_mismatch"
    [[(_, label, _)]] = check_scopes([("母公司营业收入为 345,678.90 元。", [STATEMENTS])])
    assert label == "scope_ok"


def test_an_unstated_figure_reads_as_the_groups():
    [[(_, label, reason)]] = check_scopes([("营业收入为 1,234,567.89 元。", [STATEMENTS])])
    assert (label, reason) == ("scope_ok", "unstated")
    # The parent company's figure given as if it were the company's own is the slip to catch.
    [[(_, label, reason)]] = check_scopes([("营业收入为 345,678.90 元。", [STATEMENTS])])
    assert (label, reason) == ("scope_mismatch", "unstated")


def test_owners_of_the_parent_name_no_scope_and_mixed_mentions_say_nothing():
    [figure] = figures("归属于母公司股东的净利润为 88.8 万元")
    assert claim_scope("归属于母公司股东的净利润为 88.8 万元", figure) is None
    [first, _] = figures("合并营业收入 1 元，母公司营业收入 2 元")
    assert claim_scope("合并营业收入 1 元，母公司营业收入 2 元", first) == "consolidated"
    [figure] = figures("合并与母公司口径的营业收入都是 3 元")
    assert claim_scope("合并与母公司口径的营业收入都是 3 元", figure) == "mixed"
    # Thousands separators are not clause breaks: the 母公司 of its own clause decides.
    text = "母公司利润表营业收入本期为 345,678.90 元、上年同期为 333,333.33 元，与合并口径不同"
    assert claim_scope(text, figures(text)[1]) == "parent"
    [[_, (_, label, _)]] = check_scopes([(text, [STATEMENTS])])
    assert label == "scope_ok"
    mixed = "两种口径不可混用：合并与母公司营业收入不同，母公司为 345,678.90 元以外的数"
    [[(_, label, reason)]] = check_scopes(
        [("合并、母公司营业收入均为 345,678.90 元", [STATEMENTS])]
    )
    assert (label, reason) == ("scope_unknown", "mixed_claim")
    assert mixed  # A claim that sets the two apart without one figure's clause is not unstated.


def test_a_figure_without_a_statement_title_or_under_both_is_unknown():
    [[(_, label, reason)]] = check_scopes([("营业收入为 9.9 万元。", ["营业收入 9.9 万元"])])
    assert (label, reason) == ("scope_unknown", "no_statement")
    both = STATEMENTS + "\n营业收入 1,234,567.89"  # Also under the parent statement.
    [[(_, label, reason)]] = check_scopes([("营业收入为 1,234,567.89 元。", [both])])
    assert (label, reason) == ("scope_unknown", "ambiguous")
    assert check_scopes([("增长 5.0%", [STATEMENTS])]) == [[]]  # Not money.


def test_the_key_figures_section_states_the_groups_figures():
    page = "主要会计数据和财务指标\n单位：元\n营业收入 1,234,567.89 1,111,111.11"
    [[(_, label, reason)]] = check_scopes([("营业收入为 1,234,567.89 元。", [page])])
    assert (label, reason) == ("scope_ok", "unstated")
    [[(_, label, _)]] = check_scopes([("母公司营业收入为 1,234,567.89 元。", [page])])
    assert label == "scope_mismatch"
