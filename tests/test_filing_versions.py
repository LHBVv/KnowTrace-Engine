"""K7.5 #107: which filing replaces which, and what retrieval does with it."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_query_split import CharTokenizer
from test_retrieval_filter import FilteringIndex

from kb_agent.retrieval import parent_child
from kb_agent.retrieval.companies import CompanyDirectory
from kb_agent.retrieval.local_demo import make_chunks
from kb_agent.retrieval.service import RetrievalService, recorded_pool
from kb_agent.retrieval.versions import build, targets_of
from kb_agent.storage.memory import MemoryRepository

COMPANY = dict(
    doc_company="甲乙重工股份有限公司", doc_stock_code="900009", doc_stock_abbr="甲乙重工"
)


def doc(key, name, *pages, **meta):
    return [
        dict(
            COMPANY,
            **meta,
            doc_meta_version="doc-meta-v4",
            source_id=key,
            source=name,
            location=f"第 {i} 页",
            page=i,
            text=text,
        )
        for i, text in enumerate(pages, 1)
    ]


def annual(key="annual", name="2025年年度报告.pdf", *pages):
    return doc(
        key,
        name,
        "甲乙重工股份有限公司 2025 年年度报告",
        *(pages or ("甲乙重工 2025 年营业收入 39.6 亿元。",)),
        doc_report_year=2025,
        doc_report_type="annual",
    )


def notice(key="notice", date="2026-10-31"):
    return doc(
        key,
        "关于前期会计差错更正的公告.pdf",
        "甲乙重工股份有限公司\n关于前期会计差错更正的公告\n本次更正涉及调整公司 2025 年第一季度、2025 年年度的营业收入。",
        "2025 年度营业收入调整前 39.6 亿元，调整后 28.5 亿元。",
        doc_report_type="announcement",
        doc_announce_date=date,
        doc_event_type="other",
    )


def forecast(key, title, date):
    return doc(
        key,
        f"{title}.pdf",
        f"甲乙重工股份有限公司\n{title}\n预计净利润。",
        doc_report_type="announcement",
        doc_announce_date=date,
        doc_event_type="earnings_preview",
    )


def versions_of(*filings):
    records = [row for rows in filings for row in rows]
    return build(records, CompanyDirectory(records))


def relations(versions):
    return {(r.kind, r.newer, r.older) for r in versions.relations}


def test_a_notice_names_the_periods_it_corrects_and_spans_count():
    assert targets_of("涉及调整公司 2025 年第一季度、2025 年年度的营业收入") == {
        (2025, "q1"),
        (2025, "annual"),
    }
    spanned = targets_of("追溯调整了2024 年三季度至2025年半年度期间的定期报告")
    assert spanned == {(2024, "q3"), (2024, "annual"), (2025, "q1"), (2025, "half")}
    assert targets_of("公司于 2026 年 10 月 30 日召开会议，依据 2023 年修订的规定") == frozenset()


def test_a_correction_notice_changes_part_of_the_report_it_names():
    versions = versions_of(annual(), notice())
    assert relations(versions) == {("corrected", "notice", "annual")}
    assert "部分数字已被" in versions.note("annual") and "其余内容仍有效" in versions.note("annual")
    assert "优先于原报告" in versions.note("notice")


def test_a_replacement_report_is_known_by_its_title_or_its_file_name():
    titled = doc(
        "new",
        "x.pdf",
        "2025 年年度报告（更正后）",
        doc_report_year=2025,
        doc_report_type="annual",
    )
    named = doc(
        "new",
        "2025年年度报告（更正版）.pdf",
        "2025 年年度报告",
        doc_report_year=2025,
        doc_report_type="annual",
    )
    for replacement in (titled, named):
        versions = versions_of(annual(), replacement)
        assert relations(versions) == {("replaced", "new", "annual")}
        assert "已被" in versions.note("annual") and "取代" in versions.note("annual")


def test_a_report_with_no_year_in_its_metadata_is_known_by_its_file_name():
    # A cover printing the year on a line of its own: stored as an announcement with no year.
    old = doc(
        "old",
        "2026-04-03_2025年年度报告.pdf",
        "2025\n甲乙重工\n年度报告",
        doc_report_type="announcement",
    )
    new = doc(
        "new",
        "2026-10-30_2025年年度报告（更正后）.pdf",
        "2025\n甲乙重工\n年度报告",
        doc_report_type="announcement",
    )
    summary = doc(
        "summary", "2025年年度报告摘要.pdf", "2025\n甲乙重工", doc_report_type="announcement"
    )
    versions = versions_of(old, new, summary)
    assert relations(versions) == {("replaced", "new", "old")}
    assert versions.filings["new"].period == (2025, "annual")
    assert "summary" not in versions.filings


def test_two_reports_of_one_period_with_no_mark_stay_unrelated():
    other = annual("again", "另一份.pdf")
    assert versions_of(annual(), other).relations == []


def test_restated_statements_take_the_periods_of_that_days_notice():
    statements = doc(
        "statements",
        "更正后的财务报表.pdf",
        "关于前期会计差错更正后的财务报表及相关附注",
        doc_announce_date="2026-10-31",
    )
    versions = versions_of(annual(), notice(), statements)
    assert ("corrected", "statements", "annual") in relations(versions)


def test_a_revised_forecast_replaces_the_forecast_and_the_report_gives_the_actual():
    first = forecast("first", "2025 年度业绩预告", "2026-01-30")
    revised = forecast("revised", "2025 年度业绩预告修正公告", "2026-04-24")
    versions = versions_of(first, revised, annual())
    assert relations(versions) == {
        ("revised", "revised", "first"),
        ("actual", "annual", "first"),
        ("actual", "annual", "revised"),
    }
    assert "修正" in versions.note("first") and "实际数" in versions.note("revised")


def test_filings_of_other_companies_are_not_related():
    other = [
        dict(
            row,
            doc_company="丙丁公司股份有限公司",
            doc_stock_code="900010",
            doc_stock_abbr="丙丁公司",
        )
        for row in notice()
    ]
    assert versions_of(annual(), other).relations == []


def service(*filings, **options):
    records = [row for rows in filings for row in rows]
    chunks = make_chunks(records, CharTokenizer(), 8192, profile=parent_child.LEGACY_PROFILE)
    repository = MemoryRepository(records, chunks)
    index = FilteringIndex(repository.chunks())
    return RetrievalService(
        repository, index, candidate_k=6, retrieval_filter="company_period", **options
    )


def report_pages():
    return [f"甲乙重工 2025 年营业收入 39.6 亿元，第 {i} 处。" for i in range(2, 9)]


def test_the_correction_takes_a_slot_and_every_affected_text_carries_a_note():
    result = service(
        annual("annual", "2025年年度报告.pdf", *report_pages()), notice(), filing_versions=True
    ).retrieve("甲乙重工 2025 年的营业收入是多少？", 3, strategy="dense")
    assert {e.source.source_id for e in result.evidence} == {"annual", "notice"}
    assert result.evidence[0].source.source_id == "notice"
    catalog = json.loads(result._catalog_json)
    assert all("版本提示" in row["metadata"]["document_context"] for row in catalog)
    assert "filing versions" in json.loads(result._legacy_json)["method"]


def test_a_small_company_keeps_its_candidates_at_least_as_many_as_it_selects():
    result = service(annual(), notice(), filing_versions=True).retrieve(
        "甲乙重工 2025 年的营业收入是多少？", 3, strategy="dense"
    )
    assert result.metrics["selected_count"] <= result.metrics["candidate_count"]


def test_the_recorded_pool_holds_every_item_handed_off_and_keeps_its_size():
    def item(text, **extra):
        return dict(text=text, metadata=extra)

    a, b, c, d = item("甲"), item("乙"), item("丙"), item("丁")
    noted = item("丁", document_context="版本提示")
    new = item("新")
    pool = recorded_pool([new, noted], [new], [a, b, c, d])
    assert pool == [new, a, b, noted]  # the tail may go, a selected item may not
    assert recorded_pool([a], [], [a, b]) == [a, b]
    assert recorded_pool([a, new], [new], [a]) == [new, a]


def test_a_noted_hand_off_stays_among_the_recorded_candidates():
    seen = []
    retrieved = service(annual(), notice(), filing_versions=True, observer=seen.append).retrieve(
        "甲乙重工 2025 年的营业收入是多少？", 3, strategy="dense"
    )
    assert "filing versions" in json.loads(retrieved._legacy_json)["method"]
    assert all(item in seen[0]["candidates"] for item in seen[0]["selected"])


def table_notice():
    return doc(
        "notice",
        "关于前期会计差错更正的公告.pdf",
        "甲乙重工股份有限公司\n关于前期会计差错更正的公告\n本次更正涉及调整公司 2025 年第一季度、2025 年年度的营业收入。",
        "（一）对 2025 年第一季度财务报表的影响\n项目 调整前金额 调整金额 调整后金额\n"
        "其中：营业收入 700.00 -200.00 500.00",
        "（二）对 2025 年年度财务报表的影响\n项目 调整前金额 调整金额 调整后金额\n"
        "其中：营业收入 3,959.37 -1,106.94 2,852.43\n经营活动产生的现金流量净额 -63.15 -102.00 -165.15",
        doc_report_type="announcement",
        doc_announce_date="2026-10-31",
        doc_event_type="other",
    )


def test_a_notices_tables_give_each_figure_with_its_period():
    versions = versions_of(annual(), table_notice())
    assert {(c.period, c.item, c.before, c.after) for c in versions.changes} == {
        ((2025, "q1"), "营业收入", "700.00", "500.00"),
        ((2025, "annual"), "营业收入", "3,959.37", "2,852.43"),
        ((2025, "annual"), "经营活动产生的现金流量净额", "-63.15", "-165.15"),
    }


def restated_notice():
    # As a real restatement prints it: a line that is only the period, an impact column and a
    # rate column, labels wrapped onto their own lines, and tables running over pages.
    return doc(
        "notice",
        "前期会计差错更正及追溯调整公告.pdf",
        "甲乙重工股份有限公司\n前期会计差错更正及追溯调整公告\n"
        "公司对 2024 年度、2025 年度的财务数据进行追溯调整。",
        "2\n单位：元\n项目\n2024 年 12 月 31 日和 2024 年年度\n调整前 影响数 调整后 影响比例\n"
        "营业收入 560.00 7.00 567.00 1.25%",
        "3\n其中：归属于母\n公司所有者的净\n利润（扣非前）\n97.00 3.00 100.00 3.09%\n"
        "其中：归属于母\n公司所有者的净\n利润（扣非后）\n96.00 3.00 99.00 3.12%\n"
        "少数股东权益 - - - -\n项目\n2025 年 12 月 31 日和 2025 年年度\n"
        "调整前 影响数 调整后 影响比例\n单位：元\n合同负债 251.00 -32.00 219.00 -12.75%\n"
        "加权平均净资产\n收益率 % （扣非\n25.37% -0.91% 24.46% -",
        "4\n前）\n加权平均净资产\n收益率 % （扣非\n后）\n24.86% -0.90% 23.96% -\n"
        "其中：归属于母\n公司所有者的净\n利润（扣非前）\n107.65 -0.61 107.04 -0.57%",
        doc_report_type="announcement",
        doc_announce_date="2026-10-30",
        doc_event_type="other",
    )


def test_a_table_under_a_period_line_keeps_its_period_over_the_page():
    versions = versions_of(annual(), restated_notice())
    assert {(c.period[0], c.item, c.before, c.after) for c in versions.changes} == {
        (2024, "营业收入", "560.00", "567.00"),
        (2024, "归属于母公司所有者的净利润（扣非前）", "97.00", "100.00"),
        (2024, "归属于母公司所有者的净利润（扣非后）", "96.00", "99.00"),
        (2025, "合同负债", "251.00", "219.00"),
        (2025, "加权平均净资产收益率%（扣非前）", "25.37%", "24.46%"),
        (2025, "加权平均净资产收益率%（扣非后）", "24.86%", "23.96%"),
        (2025, "归属于母公司所有者的净利润（扣非前）", "107.65", "107.04"),
    }


def test_a_question_finds_a_row_in_its_own_words():
    versions = versions_of(annual(), restated_notice())

    def after(question):
        return [c.after for c in versions.changes_for(question, {"notice"})]

    assert after("甲乙重工 2025 年度归属于上市公司股东的净利润是多少？") == ["107.04"]
    # 母公司 inside the owner's name is the consolidated line, not the parent's statements.
    assert after("甲乙重工 2025 年度归属于母公司所有者的净利润是多少？") == ["107.04"]
    assert after("甲乙重工 2024 年归母净利润是多少？") == ["100.00"]
    assert after("甲乙重工 2024 年度扣除非经常性损益后的归母净利润是多少？") == ["99.00"]
    assert after("甲乙重工 2025 年加权平均净资产收益率是多少？") == ["24.46%"]
    assert after("甲乙重工 2025 年扣除非经常性损益前的加权平均净资产收益率？") == ["24.46%"]
    assert after("甲乙重工 2025 年扣非后的加权平均净资产收益率是多少？") == ["23.96%"]


def test_a_page_says_which_period_each_part_of_its_table_belongs_to():
    versions = versions_of(annual(), restated_notice())
    note = versions.page_note("notice", "第 3 页")
    assert (
        "归属于母公司所有者的净利润（扣非前）至归属于母公司所有者的净利润（扣非后）属于 2024 年"
        in note
    )
    assert "合同负债至加权平均净资产收益率%（扣非前）属于 2025 年" in note
    # A row of the page's table is a record of its own, with no heading of its own either.
    assert versions.page_note("notice", "第 3 页，表 1，R1C1:R1C5") == note
    assert versions.page_note("notice", "第 1 页") == ""
    assert versions.page_note("annual", "第 3 页") == ""


def test_a_question_finds_the_row_of_its_item_and_period():
    versions = versions_of(annual(), table_notice())
    year = versions.changes_for("甲乙重工 2025 年的营业收入是多少？", {"notice"})
    assert [(c.period, c.after) for c in year] == [((2025, "annual"), "2,852.43")]
    quarter = versions.changes_for("甲乙重工 2025 年第一季度的营业收入是多少？", {"notice"})
    assert [c.after for c in quarter] == ["500.00"]
    assert versions.changes_for("甲乙重工 2025 年的总资产是多少？", {"notice"}) == []


def test_consolidated_is_the_default_and_the_parent_company_must_be_asked_for():
    both = doc(
        "notice",
        "关于前期会计差错更正的公告.pdf",
        "甲乙重工股份有限公司\n关于前期会计差错更正的公告\n本次更正涉及 2025 年度。",
        "（1）对2025年度合并财务报表的影响\n项目 调整前 调整金额 调整后\n营业收入 300.00 -20.00 280.00",
        "（2）对2025年度母公司财务报表的影响\n项目 调整前 调整金额 调整后\n营业收入 200.00 -10.00 190.00",
        doc_report_type="announcement",
        doc_announce_date="2026-10-31",
        doc_event_type="other",
    )
    versions = versions_of(annual(), both)
    consolidated = versions.changes_for("甲乙重工 2025 年的营业收入是多少？", {"notice"})
    assert [c.after for c in consolidated] == ["280.00"]
    parent = versions.changes_for("甲乙重工 2025 年母公司的营业收入是多少？", {"notice"})
    assert [c.after for c in parent] == ["190.00"]
    assert "母公司" in parent[0].note()


def test_the_page_with_the_asked_figure_comes_first_with_its_change():
    result = service(
        annual("annual", "2025年年度报告.pdf", *report_pages()),
        table_notice(),
        filing_versions=True,
    ).retrieve("甲乙重工 2025 年第一季度的营业收入是多少？", 3, strategy="dense")
    first = json.loads(result._catalog_json)[0]
    assert first["metadata"]["location"] == "第 2 页"
    assert "调整前 700.00，调整后 500.00" in first["metadata"]["document_context"]


def test_a_text_the_agent_chose_gets_the_same_note():
    filings = (annual(), table_notice())
    on = service(*filings, filing_versions=True)
    assert "部分数字已被" in on.version_note("2025 年的营业收入是多少？", "annual", "第 1 页")
    assert "调整后 2,852.43" in on.version_note(
        "甲乙重工 2025 年的营业收入是多少？", "notice", "第 3 页"
    )
    # Any page of the notice: the agent may hold the page before the one printing the row.
    assert "调整后 2,852.43" in on.version_note(
        "甲乙重工 2025 年的营业收入是多少？", "notice", "第 2 页"
    )
    assert "调整后" not in on.version_note(
        "甲乙重工 2025 年的营业收入是多少？", "annual", "第 1 页"
    )
    assert service(*filings).version_note("2025 年的营业收入是多少？", "annual", "第 1 页") == ""


def test_off_the_hand_off_is_what_it_was():
    filings = (annual("annual", "2025年年度报告.pdf", *report_pages()), notice())
    plain = service(*filings).retrieve("甲乙重工 2025 年的营业收入是多少？", 3, strategy="dense")
    assert "versions" not in json.loads(plain._legacy_json)
    assert all("document_context" not in row["metadata"] for row in json.loads(plain._catalog_json))


def test_a_question_with_no_corrected_filing_is_left_alone():
    filings = (annual("annual", "2025年年度报告.pdf", *report_pages()),)
    on = service(*filings, filing_versions=True).retrieve(
        "甲乙重工 2025 年的营业收入是多少？", 3, strategy="dense"
    )
    off = service(*filings).retrieve("甲乙重工 2025 年的营业收入是多少？", 3, strategy="dense")
    assert on._catalog_json == off._catalog_json
    assert json.loads(on._legacy_json)["method"] == json.loads(off._legacy_json)["method"]


def test_asked_only_a_question_on_a_changed_figure_gets_the_same_slots():
    filings = (annual("annual", "2025年年度报告.pdf", *report_pages()), table_notice())
    question = "甲乙重工 2025 年第一季度的营业收入是多少？"
    on = service(*filings, filing_versions=True).retrieve(question, 3, strategy="dense")
    asked = service(*filings, filing_versions=True, versions_asked_only=True).retrieve(
        question, 3, strategy="dense"
    )
    assert asked._catalog_json == on._catalog_json
    assert "调整后 500.00" in json.loads(asked._catalog_json)[0]["metadata"]["document_context"]


def test_asked_only_any_other_question_keeps_its_hand_off_with_the_notes():
    filings = (annual("annual", "2025年年度报告.pdf", *report_pages()), notice())
    question = "甲乙重工 2025 年的营业收入是多少？"
    off = service(*filings).retrieve(question, 3, strategy="dense")
    asked = service(*filings, filing_versions=True, versions_asked_only=True).retrieve(
        question, 3, strategy="dense"
    )
    plain, noted = json.loads(off._catalog_json), json.loads(asked._catalog_json)
    assert [row["text"] for row in noted] == [row["text"] for row in plain]
    assert all("版本提示" in row["metadata"]["document_context"] for row in noted)
    assert "filing versions (notes)" in json.loads(asked._legacy_json)["method"]


def test_asked_only_the_period_of_a_replaced_report_counts_as_asking_a_changed_figure():
    replacement = doc(
        "new",
        "2025年年度报告（更正后）.pdf",
        "甲乙重工股份有限公司 2025 年年度报告（更正后）",
        "甲乙重工 2025 年营业收入 38.2 亿元。",
        doc_report_year=2025,
        doc_report_type="annual",
    )
    filings = (annual("annual", "2025年年度报告.pdf", *report_pages()), replacement)
    question = "甲乙重工 2025 年的营业收入是多少？"
    on = service(*filings, filing_versions=True).retrieve(question, 3, strategy="dense")
    asked = service(*filings, filing_versions=True, versions_asked_only=True).retrieve(
        question, 3, strategy="dense"
    )
    assert asked._catalog_json == on._catalog_json
    assert "new" in {e.source.source_id for e in asked.evidence}
