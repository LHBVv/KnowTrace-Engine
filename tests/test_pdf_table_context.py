"""Nearby labels and cross-page identity, using only self-authored PDFs."""

import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pdfplumber
import pytest
from pdf_table_fixtures import (
    Cell,
    Page,
    Table,
    Text,
    continuation_away_from_page_edges,
    continuation_pages,
    financial_table,
    unrelated_pages,
    write_pdf,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.ingestion.pdf_table_context import annotate_table, link_tables
from kb_agent.ingestion.pdf_table_geometry import find_page_tables


def annotated(tmp_path, pages, name="synthetic.pdf"):
    path = write_pdf(tmp_path / name, pages)
    with pdfplumber.open(path) as document:
        return [
            annotate_table(page, table)
            for page in document.pages
            for table in find_page_tables(page)
        ]


def test_labels_and_merged_headers_keep_literal_source_and_physical_origin(tmp_path):
    table = annotated(tmp_path, [financial_table()])[0]
    assert table["title"]["value"] == "合并利润表"
    assert table["unit"]["value"] == "万元"
    assert table["period"]["value"] == "2025年度"
    assert table["scope"]["value"] == "合并"
    assert table["header_rows"] == [1, 2]
    assert table["header_status"] == "heuristic"
    for key in ("title", "unit", "period", "scope"):
        assert table[key]["status"] == "observed"
        assert table[key]["page"] == 1
        assert len(table[key]["bbox"]) == 4
    second, third = table["column_headers"]["2"], table["column_headers"]["3"]
    assert [entry["text"] for entry in second] == ["本期与上期金额", "2025年度"]
    assert [entry["text"] for entry in third] == ["本期与上期金额", "2024年度"]
    assert second[0] == third[0]
    assert (second[0]["row"], second[0]["column"], second[0]["column_span"]) == (1, 2, 2)


def test_missing_context_is_unknown_despite_filename_and_header_years(tmp_path):
    page = replace(financial_table(), text=())
    table = annotated(tmp_path, [page], name="2030年度-单位亿元.pdf")[0]
    for key in ("title", "unit", "period", "scope"):
        assert table[key] == dict(value="", status="unknown", page=None, bbox=None)
    assert table["column_headers"]["2"][-1]["text"] == "2025年度"


@pytest.mark.parametrize(
    "lines",
    [
        (Text("合并利润表 单位：万元 币种：人民币", 50, 90), Text("报告期：2025年度", 50, 120)),
        (Text("合并利润表", 50, 90), Text("报告期：2025年度 单位：万元", 50, 120)),
    ],
)
def test_adjacent_explicit_labels_do_not_swallow_caption_or_other_fields(tmp_path, lines):
    table = annotated(tmp_path, [replace(financial_table(), text=lines)])[0]
    assert table["title"]["value"] == "合并利润表"
    assert table["unit"]["value"] == "万元"
    assert table["period"]["value"] == "2025年度"


def test_explicit_continuation_links_identity_without_mutating_physical_cells(tmp_path):
    tables = annotated(tmp_path, continuation_pages())
    original = deepcopy(tables)
    linked = link_tables(tables)
    assert tables == original
    assert len(linked) == 2
    assert linked[0]["logical_id"] == linked[1]["logical_id"]
    assert linked[0]["table_pages"] == linked[1]["table_pages"] == [1, 2]
    assert linked[1]["continued_from"] == dict(page=1, number=1)
    for current, previous in zip(linked, original, strict=True):
        assert current["cells"] == previous["cells"]
        assert current["grid"] == previous["grid"]
        assert current["bbox"] == previous["bbox"]
    assert any(cell["text"] == "-987.6500" for cell in linked[1]["cells"])


@pytest.mark.parametrize("source", [unrelated_pages, continuation_away_from_page_edges])
def test_same_shaped_tables_do_not_link_without_matching_title_and_boundary(tmp_path, source):
    tables = link_tables(annotated(tmp_path, source()))
    assert len({table["logical_id"] for table in tables}) == 2
    assert all(table["continued_from"] is None for table in tables)


@pytest.mark.parametrize(
    "field,value", [("unit", "元"), ("period", "2026年度"), ("scope", "母公司")]
)
def test_continuation_refuses_unit_period_or_scope_conflicts(tmp_path, field, value):
    tables = annotated(tmp_path, continuation_pages())
    tables[1][field]["value"] = value
    linked = link_tables(tables)
    assert linked[0]["logical_id"] != linked[1]["logical_id"]


@pytest.mark.parametrize("caption", ["合并利润表（续表）", "续表：合并利润表", "续表"])
def test_headerless_continuation_inherits_original_context_provenance_only(tmp_path, caption):
    first = continuation_pages()[0]
    second = Page(
        text=(Text(caption, 50, 90),),
        tables=(
            Table(
                (
                    Cell(1, 1, "自编支出"),
                    Cell(1, 2, "9.00"),
                    Cell(1, 3, "8.00"),
                    Cell(2, 1, "自编余额"),
                    Cell(2, 2, "7.00"),
                    Cell(2, 3, "6.00"),
                ),
                heights=(28, 28),
            ),
        ),
    )
    tables = annotated(tmp_path, [first, second])
    linked = link_tables(tables)
    assert linked[0]["logical_id"] == linked[1]["logical_id"]
    assert linked[1]["header_rows"] == []
    assert linked[1]["header_status"] == "inherited"
    assert linked[1]["column_headers"] == linked[0]["column_headers"]
    assert linked[1]["unit"]["value"] == "万元"
    assert linked[1]["unit"]["status"] == "inherited"
    assert linked[1]["unit"]["page"] == 1
    assert linked[1]["unit"]["bbox"] == linked[0]["unit"]["bbox"]
    assert linked[1]["period"]["status"] == "inherited"
    assert linked[1]["cells"] == tables[1]["cells"]


def test_missing_value_data_row_is_not_promoted_to_a_header(tmp_path):
    source = financial_table()
    rows = source.tables[0]
    changed = tuple(
        replace(cell, text="—") if cell.row == 3 and cell.column in {2, 3} else cell
        for cell in rows.cells
    )
    page = replace(source, tables=(replace(rows, cells=changed),))
    table = annotated(tmp_path, [page])[0]
    assert table["header_rows"] == [1, 2]
    assert all(
        entry["text"] != "营业收入"
        for entries in table["column_headers"].values()
        for entry in entries
    )


def test_bare_year_header_and_gap_rows_are_not_data_or_missing_labels(tmp_path):
    page = Page(
        text=(Text("自编财务表", 50, 90),),
        tables=(
            Table(
                (
                    Cell(1, 1, "项目"),
                    Cell(1, 2, "2025"),
                    Cell(1, 3, "2024"),
                    Cell(2, 1, "营业收入"),
                    Cell(2, 2, "12.00"),
                    Cell(2, 3, "11.00"),
                    Cell(3, 1, "研发费用"),
                    Cell(3, 2, "3.00"),
                    Cell(3, 3, "2.00"),
                ),
                heights=(26, 28, 28),
                ruled=False,
            ),
        ),
    )
    table = annotated(tmp_path, [page])[0]
    assert table["strategy"] == "text"
    assert table["header_rows"] == [1]
    assert table["column_headers"]["2"][0]["text"] == "2025"
    assert table["period"]["status"] == "unknown"


def two_column_table(*headers):
    """A ruled 项目/value table under the given header labels, with one data row."""
    cells = [Cell(1, 1, "项目")] + [Cell(1, i, h) for i, h in enumerate(headers, 2)]
    cells += [Cell(2, 1, "营业收入")] + [Cell(2, i, "12.00") for i in range(2, len(headers) + 2)]
    return Table(tuple(cells), widths=(165,) + (120,) * len(headers), heights=(26, 28))


@pytest.mark.parametrize(
    "line,headers,period",
    [
        # #84: a year inside narrative above the table is not the table's period.
        ("自编公司在 2025 年已完成转型，持续推进。", ("金额",), ""),
        # A caption that names the period is still read.
        ("九、2025年分季度主要财务数据", ("第一季度", "第二季度"), "2025年"),
        # Columns that name periods themselves take no single period from a caption.
        ("2026年6月30日", ("期末余额", "期初余额"), ""),
        ("自编财务数据 2026年1-6月", ("本报告期", "上年同期"), ""),
        # A row of another table, a document number or a stray cell fragment is not a caption.
        ("2031年及以后 3,285,295", ("金额",), ""),
        ("2023年限制性", ("金额",), ""),
        # A date by itself is.
        ("（2025年12月31日）", ("金额",), "2025年12月31日"),
    ],
)
def test_a_nearby_date_is_the_period_only_when_it_stands_in_a_caption(
    tmp_path, line, headers, period
):
    page = Page(text=(Text(line, 50, 120),), tables=(two_column_table(*headers),))
    table = annotated(tmp_path, [page])[0]
    assert table["period"]["value"] == period
    assert table["period"]["status"] == ("observed" if period else "unknown")


def test_comparative_title_does_not_assign_one_scope_to_both_sets_of_values(tmp_path):
    page = financial_table()
    page = replace(
        page,
        text=tuple(
            replace(item, value=item.value.replace("合并利润表", "合并及母公司利润对照表"))
            for item in page.text
        ),
    )
    table = annotated(tmp_path, [page])[0]
    assert "合并" in table["title"]["value"] and "母公司" in table["title"]["value"]
    assert table["scope"]["status"] == "unknown"
    assert table["scope"]["value"] == ""
