"""Document metadata from the document's own first pages (#36); synthetic covers only."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.ingestion import document_metadata


def rows(*texts, path="E:/自编/filing.pdf"):
    return [
        dict(source_id="doc", source_path=path, location=f"第 {i} 页", page=i, text=text)
        for i, text in enumerate(texts, 1)
    ]


def test_cover_and_profile_pages_give_company_code_period_and_type():
    records = rows(
        "自编示范科技股份有限公司 2025 年年度报告 | 1 / 120",
        "重要提示 | 本公司董事会保证年度报告内容真实。",
        "第二节 公司简介 | 股票简称 示范科技 | 股票代码 300999",
    )
    assert document_metadata.extract(records) == dict(
        doc_meta_version="doc-meta-v4",
        doc_company="自编示范科技股份有限公司",
        doc_stock_code="300999",
        doc_stock_abbr="示范科技",
        doc_report_year=2025,
        doc_report_type="annual",
        doc_file_type="pdf",
    )


def test_half_year_reports_are_not_read_as_annual():
    meta = document_metadata.extract(
        rows("自编示范股份有限公司2026年半年度报告", "公司代码：600999")
    )
    assert (meta["doc_report_year"], meta["doc_report_type"]) == (2026, "half")
    assert meta["doc_stock_code"] == "600999"


def test_a_year_followed_by_the_report_name_is_read_too():
    # #82: banks write "2025年度报告"; v1 wanted "2025 年年度报告" and left both fields unknown.
    for cover in ("自编银行股份有限公司 2025 年度报告", "自编银行股份有限公司2025年度报告（A股）"):
        meta = document_metadata.extract(rows(cover, "公司代码：600999"))
        assert (meta["doc_report_year"], meta["doc_report_type"]) == (2025, "annual")
    half = document_metadata.extract(rows("自编银行股份有限公司2026年半年度报告（A股）"))
    assert (half["doc_report_year"], half["doc_report_type"]) == (2026, "half")
    # Other phrases that begin with a year are not report names.
    meta = document_metadata.extract(rows("自编银行 2025 年度利润分配方案，2025 年度股东会"))
    assert "doc_report_year" not in meta and "doc_report_type" not in meta


def test_what_is_not_stated_is_absent_never_guessed():
    meta = document_metadata.extract(
        rows("一份没有封面的自编材料", path="E:/自编/600519_2025_annual.txt")
    )
    # The file name has a code and a year, but metadata comes from the text only.
    assert meta == dict(doc_meta_version="doc-meta-v4")


def test_table_rows_and_late_pages_are_not_read():
    records = rows(*(["正文"] * 13), "股票代码：300999")
    records.insert(
        1, dict(records[0], location="第 1 页表格行 1", pdf_table_id="t", text="股票代码：111111")
    )
    assert "doc_stock_code" not in document_metadata.extract(records)


def test_annotate_copies_every_record_and_replaces_stale_fields():
    records = rows("自编示范股份有限公司 2024 年年度报告", "正文")
    records[1]["doc_company"] = "旧值股份有限公司"
    annotated = document_metadata.annotate(records)
    assert all(r["doc_company"] == "自编示范股份有限公司" for r in annotated)
    assert all(r["doc_report_year"] == 2024 for r in annotated)
    assert records[0].get("doc_meta_version") is None  # Inputs are not modified.
    assert document_metadata.annotate(annotated) == annotated
    assert document_metadata.annotate([]) == []
    assert all(
        type(v) in {str, int} for r in annotated for k, v in r.items() if k.startswith("doc_")
    )


def test_a_market_data_document_gives_code_short_name_year_and_type_market():
    # The title kb_agent.market.write_documents writes (#94); no 股份有限公司, no report.
    meta = document_metadata.extract(
        rows(
            "自编示范（股票代码：300999，股票简称：自编示范）2025 年日行情",
            "行情数据，非公告原文。",
            path="E:/自编/300999_2025_market.docx",
        )
    )
    assert meta == dict(
        doc_meta_version="doc-meta-v4",
        doc_stock_code="300999",
        doc_stock_abbr="自编示范",
        doc_report_year=2025,
        doc_report_type="market",
        doc_file_type="docx",
    )


def test_a_report_title_wins_over_a_market_phrase():
    meta = document_metadata.extract(
        rows("自编示范股份有限公司 2025 年年度报告", "2024 年日行情回顾")
    )
    assert (meta["doc_report_year"], meta["doc_report_type"]) == (2025, "annual")


def notice(title, *, body="正文", signature="自编示范股份有限公司董事会\n2026年6月22日"):
    """A synthetic announcement: number line, company, title, the board's statement, body."""
    return rows(
        "证券代码：600999 证券简称：自编示范 公告编号：临2026-015\n自编示范股份有限公司\n"
        f"{title}\n本公司董事会及全体董事保证本公告内容不存在任何虚假记载。\n{body}",
        f"特此公告。\n{signature}",
    )


def test_an_announcement_gives_its_signature_date_and_event_not_a_report_year():
    # The body names the annual report; the announcement is not one (#90).
    meta = document_metadata.extract(
        notice("2025年年度权益分派实施公告", body="经 2025 年年度报告披露，每股派发现金红利。")
    )
    assert meta == dict(
        doc_meta_version="doc-meta-v4",
        doc_company="自编示范股份有限公司",
        doc_stock_code="600999",
        doc_stock_abbr="自编示范",
        doc_report_type="announcement",
        doc_announce_date="2026-06-22",
        doc_event_type="dividend",
        doc_file_type="pdf",
    )


@pytest.mark.parametrize(
    ("title", "event"),
    [
        # The subject ends the title: a price adjustment after a dividend is a buyback notice.
        ("关于实施2025年中期权益分派后调整回购股份价格上限的公告", "buyback"),
        ("关于与关联方共同投资的关联交易公告", "related_party"),
        ("关于控股股东增持公司股份计划的公告", "shareholding"),
        ("2026年前三季度业绩预告", "earnings_preview"),
        ("关于2025年年度报告的问询函的回复公告", "inquiry"),
        ("2026年9月产销快报", "operating_data"),
        ("关于为全资子公司提供担保的公告", "guarantee"),
        ("关于召开2026年第一次临时股东会的公告", "other"),
        # 暨 joins two subjects; the event comes first.
        ("关于回购股份实施结果暨股份变动的公告", "buyback"),
        ("关于在财务公司办理存款业务暨关联交易的公告", "related_party"),
    ],
)
def test_the_last_event_word_of_the_title_names_the_event(title, event):
    meta = document_metadata.extract(notice(title))
    assert (meta["doc_report_type"], meta["doc_event_type"]) == ("announcement", event)
    assert "doc_report_year" not in meta


def test_signature_dates_in_chinese_numerals_and_missing_ones():
    meta = document_metadata.extract(
        notice(
            "关于回购股份进展的公告",
            signature="自编示范股份有限公司董事会\n二〇二六年十二月三十一日",
        )
    )
    assert meta["doc_announce_date"] == "2026-12-31"
    spaced = document_metadata.extract(
        notice(
            "关于回购股份进展的公告", signature="自编示范股份有限公司\n董 事 会\n2026 年 3 月 28 日"
        )
    )
    assert spaced["doc_announce_date"] == "2026-03-28"  # Shenzhen filings space the board out.
    unsigned = document_metadata.extract(notice("关于回购股份进展的公告", signature="特此公告。"))
    assert "doc_announce_date" not in unsigned and unsigned["doc_event_type"] == "buyback"


def test_a_periodic_report_cover_with_a_notice_number_stays_a_report():
    meta = document_metadata.extract(
        rows(
            "证券代码：300999 证券简称：自编示范 公告编号：2026-005\n自编示范股份有限公司\n2025年年度报告"
        )
    )
    assert (meta["doc_report_year"], meta["doc_report_type"]) == (2025, "annual")
    assert "doc_event_type" not in meta and "doc_announce_date" not in meta


def test_an_investor_relations_record_gives_its_date_row():
    meta = document_metadata.extract(
        rows(
            "证券代码：300999 证券简称：自编示范\n自编示范股份有限公司投资者关系活动记录表\n编号：2026-012\n"
            "投资者关系活动类别 特定对象调研\n时间 2026年9月29日 14:00-15:00",
            "投资者关系活动主要内容介绍 ……\n日期 2026年9月30日",
        )
    )
    assert (meta["doc_report_type"], meta["doc_announce_date"]) == ("ir_record", "2026-09-30")
    assert "doc_event_type" not in meta
    timed = document_metadata.extract(
        rows("自编示范股份有限公司投资者关系活动记录表\n时间：2026年9月29日")
    )
    assert timed["doc_announce_date"] == "2026-09-29"


def test_a_prospectus_gives_its_signing_date():
    meta = document_metadata.extract(
        rows(
            "自编示范股份有限公司\n首次公开发行股票招股说明书\n保荐人（主承销商）：自编证券",
            "本招股说明书签署日期：2018年5月28日",
        )
    )
    assert (meta["doc_report_type"], meta["doc_announce_date"]) == ("prospectus", "2018-05-28")
    assert "doc_report_year" not in meta


def test_a_report_about_the_company_names_it_without_guanyu():
    meta = document_metadata.extract(
        rows("会计师事务所\n关于自编示范股份有限公司\n2025年度募集资金存放与使用情况\n鉴证报告")
    )
    assert meta["doc_company"] == "自编示范股份有限公司"


def test_shanghai_numbers_and_unnumbered_disclosures_are_announcements():
    numbered = document_metadata.extract(
        rows(
            "证券简称：自编示范 证券代码：600999 编号：临 2025－054\n自编示范股份有限公司\n2026 年第三季度主要经营数据公告\n本公司董事会保证"
        )
    )
    assert (numbered["doc_report_type"], numbered["doc_event_type"]) == (
        "announcement",
        "operating_data",
    )
    report = document_metadata.extract(
        rows(
            "自编示范股份有限公司\n简式权益变动报告书\n上市公司名称：自编示范股份有限公司\n股票代码：300999\n"
            "简式权益变动报告书签署日期：2026 年 4 月 23 日"
        )
    )
    assert report["doc_report_type"] == "announcement"
    assert (report["doc_announce_date"], report["doc_event_type"]) == ("2026-04-23", "shareholding")
    # A page that names no company is not a disclosure, whatever its words.
    assert "doc_report_type" not in document_metadata.extract(rows("一份自编说明"))


def test_record_dates_written_with_dashes_and_periods():
    dashed = document_metadata.extract(
        rows(
            "证券代码：300999\n自编示范股份有限公司\n投资者关系活动记录表\n时间 2026-09-29\n地点 自编"
        )
    )
    assert dashed["doc_announce_date"] == "2026-09-29"
    period = document_metadata.extract(
        rows("自编示范股份有限公司\n投资者关系活动记录表\n时间 2026 年7 月26 日至8 月21 日")
    )
    assert period["doc_announce_date"] == "2026-08-21"


def test_a_title_broken_by_spaces_and_line_ends_still_names_its_event():
    meta = document_metadata.extract(
        rows(
            "证券代码：300999 公告编号：2024-016\n自编示范科技 股份有限公司\n关于 2024 年度日常关联交\n易预计的公告\n"
            "本公司及董事会全体成员保证。自编示范科技股份有限公司（以下简称“公司”）审议通过了议案。"
        )
    )
    assert meta["doc_event_type"] == "related_party"


def test_a_disclosure_that_opens_with_a_contents_page_is_read_from_its_second_page():
    meta = document_metadata.extract(
        rows(
            "一、涉及财务公司关联交易的专项说明……第 1—2 页\n二、金融业务情况汇总表……第 3 页",
            "关于自编示范股份有限公司\n涉及财务公司关联交易的存款、贷款等金融业务的专项说明\n"
            "我们审计了自编示范股份有限公司 2025 年度财务报表。",
        )
    )
    assert (meta["doc_report_type"], meta["doc_event_type"]) == ("announcement", "related_party")
    # A lawyer's opinion whose agenda names the annual report is not that report.
    opinion = document_metadata.extract(
        rows(
            "律师事务所 上海市银城中路",
            "根据公司公告的《自编示范股份有限公司关于召开2025年年度股东会的通知》，"
            "本次股东会审议通过了《2025年年度报告及其摘要》。",
        )
    )
    assert opinion["doc_report_type"] == "announcement" and "doc_report_year" not in opinion
    # A report whose cover holds no text keeps its title on the second page.
    report = document_metadata.extract(rows("", "自编示范股份有限公司 2025 年年度报告"))
    assert (report["doc_report_type"], report["doc_report_year"]) == ("annual", 2025)
