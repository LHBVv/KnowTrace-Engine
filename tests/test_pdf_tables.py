"""Self-authored PDF text/position contracts; no models or real documents."""

import json
import socket
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
from pdf_table_fixtures import (
    Cell,
    Page,
    Table,
    Text,
    aligned_prose_page,
    continuation_away_from_page_edges,
    continuation_pages,
    cropped_table_page,
    financial_table,
    merged_numeric_page,
    plain_page,
    rotated_table_page,
    unrelated_pages,
    write_pdf,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.ingestion.load_documents import load_file
from kb_agent.ingestion.pdf_documents import MAX_HEADER_TEXT, MAX_PREFIX_TEXT
from kb_agent.retrieval.local_demo import make_chunks


class CharacterTokenizer:
    """One token per character: the worst case the prefix bound must survive."""

    def encode(self, text, add_special_tokens=True, **kwargs):
        return list(text) + ([0, 0] if add_special_tokens else [])


def table_rows(result, *, page=None):
    return [
        record
        for record in result.records
        if "pdf_table_id" in record and (page is None or record["page"] == page)
    ]


def context(record):
    return json.loads(record["pdf_table_context"])


def body(record):
    return record["text"][len(record.get("context_prefix", "")) :]


def test_financial_rows_preserve_raw_values_headers_unit_period_and_cell_positions(tmp_path):
    path = write_pdf(tmp_path / "synthetic-financial.pdf", [financial_table()])
    with patch.object(socket, "create_connection", side_effect=AssertionError("network forbidden")):
        result = load_file(path)
    ordinary = [row for row in result.records if row["location"] == "第 1 页"]
    assert len(ordinary) == 1 and "合并利润表" in ordinary[0]["text"]
    rows = {record["pdf_row"]: record for record in table_rows(result)}
    assert set(rows) == {1, 2, 3, 4}
    assert rows[3]["location"] == "第 1 页，表 1，R3C1:R3C3"
    assert rows[3]["pdf_table_columns"] == 3
    assert rows[3]["pdf_table_strategy"] == "lines"
    assert "1,234.00" in body(rows[3])
    assert "12.3400" in body(rows[4])
    facts = json.loads(rows[3]["pdf_table_cells"])
    original = next(cell for cell in facts if cell.get("text") == "1,234.00")
    assert original["row"] == 3 and original["column"] == 2
    assert original["bbox"] == pytest.approx([215, 212, 335, 240])
    details = context(rows[3])
    assert details["header_rows"] == [1, 2]
    assert "万元" in details["unit"]["value"]
    assert details["unit"]["status"] == "observed"
    assert "2025" in details["period"]["value"]
    assert details["scope"]["value"] == "合并"
    assert "2024年度" in json.dumps(details["column_headers"], ensure_ascii=False)
    assert "项目" in rows[3]["context_prefix"]
    assert "万元" in rows[3]["context_prefix"]
    assert all(row["source_path"] == str(path.resolve()) for row in result.records)
    assert result.total_units == 1 and result.skipped_units == 0


def test_shared_header_is_present_once_without_losing_its_column_mapping(tmp_path):
    result = load_file(write_pdf(tmp_path / "synthetic-compact-headers.pdf", [financial_table()]))
    record = next(row for row in table_rows(result) if row["pdf_row"] == 3)
    prefix = record["context_prefix"]
    assert prefix.count("金额") == 1
    assert "C2-C3" in prefix
    assert all(text in prefix for text in ("项目", "2025年度", "2024年度", "万元", "2025年"))
    headers = context(record)["column_headers"]
    assert any(item["text"] == "本期与上期金额" for item in headers["2"])
    assert any(item["text"] == "本期与上期金额" for item in headers["3"])


def test_explicit_continuation_retains_physical_pages_and_links_logical_table(tmp_path):
    path = write_pdf(tmp_path / "synthetic-continuation.pdf", continuation_pages())
    result = load_file(path)
    first, second = table_rows(result, page=1), table_rows(result, page=2)
    assert first and second
    assert len({row["pdf_table_id"] for row in first + second}) == 1
    assert all(context(row)["table_pages"] == [1, 2] for row in first + second)
    assert all("第 2 页，表 1" in row["location"] for row in second)
    assert any("-987.6500" in body(row) for row in second)
    assert all(context(row)["continued_from"] is not None for row in second)
    assert result.total_units == 2 and result.skipped_units == 0


@pytest.mark.parametrize("pages", [unrelated_pages, continuation_away_from_page_edges])
def test_same_shape_or_continuation_word_alone_cannot_join_adjacent_page_tables(tmp_path, pages):
    result = load_file(write_pdf(tmp_path / "synthetic-separate.pdf", pages()))
    first, second = table_rows(result, page=1), table_rows(result, page=2)
    assert first and second
    assert first[0]["pdf_table_id"] != second[0]["pdf_table_id"]
    assert all(context(row)["continued_from"] is None for row in second)


def test_expanding_a_merged_numeric_cell_does_not_duplicate_it_as_another_row_fact(tmp_path):
    result = load_file(write_pdf(tmp_path / "synthetic-merged-value.pdf", [merged_numeric_page()]))
    rows = {record["pdf_row"]: record for record in table_rows(result)}
    assert "12.3400" in body(rows[2])
    assert "12.3400" not in body(rows[3])
    assert "18.00" in body(rows[3])
    original = next(
        cell for cell in json.loads(rows[2]["pdf_table_cells"]) if cell.get("text") == "12.3400"
    )
    assert (original["row"], original["column"], original["row_span"]) == (2, 2, 2)


def test_report_period_is_not_guessed_from_the_file_name(tmp_path):
    page = Page(
        text=(Text("自编财务表", 50, 90), Text("单位：万元", 50, 120)),
        tables=(
            Table(
                (
                    Cell(1, 1, "项目"),
                    Cell(1, 2, "本期金额"),
                    Cell(1, 3, "上期金额"),
                    Cell(2, 1, "营业收入"),
                    Cell(2, 2, "100.00"),
                    Cell(2, 3, "90.00"),
                    Cell(3, 1, "净利润"),
                    Cell(3, 2, "10.00"),
                    Cell(3, 3, "8.00"),
                ),
                heights=(26, 28, 28),
            ),
        ),
    )
    result = load_file(write_pdf(tmp_path / "synthetic-2025-annual.pdf", [page]))
    rows = table_rows(result)
    assert rows
    assert all(context(row)["period"]["status"] == "unknown" for row in rows)
    assert all("2025" not in row["context_prefix"] for row in rows)


def test_aligned_prose_and_blank_pages_remain_plain_text_with_physical_page_gap(tmp_path):
    result = load_file(
        write_pdf(tmp_path / "synthetic-prose.pdf", [plain_page(), Page(), aligned_prose_page()])
    )
    assert table_rows(result) == []
    assert [row["page"] for row in result.records] == [1, 3]
    assert (result.total_units, result.skipped_units) == (3, 1)
    assert "普通叙述" in result.records[0]["text"]


def test_a_cid_font_without_a_unicode_map_reads_through_its_character_collection(tmp_path):
    # #81: pypdf printed the glyph ids of an Identity-H font that has no /ToUnicode map as
    # unrelated characters; the Adobe-GB1 collection the font declares still names them.
    from pypdf import PdfReader

    lines = ("自编银行股份有限公司 2025年度报告", "营业收入 1,234 1,100")
    texts = (Text(lines[0], 50, 50), Text(lines[1], 50, 80))
    unmapped = write_pdf(tmp_path / "unmapped.pdf", [Page(text=texts)], unmapped=True)
    assert lines[0] not in (PdfReader(unmapped).pages[0].extract_text() or "")
    result = load_file(unmapped)
    assert [record["text"] for record in result.records] == ["\n".join(lines)]
    assert result.diagnostics["pdf_text_pages_remapped"] == 1
    assert "1 页的字体缺少字符映射表" in result.note
    mapped = load_file(write_pdf(tmp_path / "mapped.pdf", [Page(text=texts)]))
    assert [record["text"] for record in mapped.records] == ["\n".join(lines)]
    assert mapped.diagnostics["pdf_text_pages_remapped"] == 0
    assert "字符映射表" not in mapped.note


def test_only_fonts_pdfminer_can_map_move_a_page_off_pypdf():
    from pypdf.generic import (
        ArrayObject,
        DecodedStreamObject,
        DictionaryObject,
        NameObject,
        TextStringObject,
    )

    from kb_agent.ingestion.pdf_documents import _unmapped_cid_font

    def name(value):
        return NameObject(value)

    def font(ordering="GB1", subtype="/Type0", **extra):
        info = DictionaryObject(
            {
                name("/Registry"): TextStringObject("Adobe"),
                name("/Ordering"): TextStringObject(ordering),
            }
        )
        entries = {
            name("/Subtype"): name(subtype),
            name("/Encoding"): name("/Identity-H"),
            name("/DescendantFonts"): ArrayObject(
                [DictionaryObject({name("/CIDSystemInfo"): info})]
            ),
        }
        entries.update({name("/" + key): value for key, value in extra.items()})
        return DictionaryObject(entries)

    def resources(*fonts, forms=()):
        entries = {
            name("/Font"): DictionaryObject({name(f"/F{i}"): f for i, f in enumerate(fonts)})
        }
        if forms:
            entries[name("/XObject")] = DictionaryObject(
                {name(f"/X{i}"): form for i, form in enumerate(forms)}
            )
        return DictionaryObject(entries)

    def form(inner):
        stream = DecodedStreamObject()
        stream[name("/Subtype")] = name("/Form")
        stream[name("/Resources")] = inner
        return stream

    assert _unmapped_cid_font(resources(font()))
    assert _unmapped_cid_font(resources(font("Korea1")))
    # A /ToUnicode map, an Identity collection or a simple font stay on pypdf.
    assert not _unmapped_cid_font(resources(font(ToUnicode=DecodedStreamObject())))
    assert not _unmapped_cid_font(resources(font("Identity")))
    assert not _unmapped_cid_font(resources(font(subtype="/Type1")))
    assert not _unmapped_cid_font(None)
    # Fonts used only inside a Form XObject count; a form that draws itself ends the scan.
    assert _unmapped_cid_font(resources(forms=[form(resources(font()))]))
    looping = DecodedStreamObject()
    looping[name("/Subtype")] = name("/Form")
    looping[name("/Resources")] = resources(forms=[looping])
    assert not _unmapped_cid_font(resources(forms=[looping]))


def test_a_row_label_comes_only_from_one_page_line_that_holds_its_figures_in_order():
    from kb_agent.ingestion.pdf_documents import _named, _page_label

    page = "营业收入 1,234.00 1,100.00 12.18\n净利润 100 90\n21,781,418,000.00 19,082,496,000.00"
    assert _page_label(page, ["1,234.00", "1,100.00"]) == "营业收入"
    assert _page_label(page, ["1,100.00", "1,234.00"]) == ""  # not in this order
    assert _page_label(page, ["234.00"]) == ""  # part of another figure
    assert _page_label(page, ["21,781,418,000.00"]) == ""  # the line names nothing
    assert _page_label(page + "\n净利润（调整后） 100 90", ["100", "90"]) == ""  # two labels
    assert _page_label(page + "\n净利润 100 90", ["100", "90"]) == "净利润"  # same label twice
    assert _page_label("一" * 41 + " 7.5", ["7.5"]) == ""  # body text, not a label
    # The name nearest before the figures: past a note reference, past the columns of a
    # wide table that the row's table does not hold, and not a name further left.
    assert _page_label("货币资金 1 75,424,747 54,532,541", ["75,424,747"]) == "货币资金"
    assert _page_label("本年发生 1,708,047 32,619,022", ["32,619,022"]) == "本年发生"
    assert _page_label("货币资金 100 200 应收账款 300 400", ["300", "400"]) == "应收账款"
    assert _page_label("其中： 楼宇科技 35,790,825 7.84%", ["35,790,825"]) == "其中： 楼宇科技"
    assert _page_label("-SUV 2,049,129 1,805,441 13.50%", ["2,049,129", "13.50%"]) == "-SUV"
    assert not _named("R3C1：2025 年\nR3C2：-\nR3C3：〈合并来源 R1C2，不重复原格数值〉")
    assert _named("R3C1：本报告期（合并来源 R2C3）") and _named("R1C1：拨备覆盖率(1)")
    assert _named("R7C1：-SUV") and not _named("R1C1：0.94\nR1C2：(2)")


def test_figures_caught_without_their_label_column_take_it_from_the_page_line(tmp_path):
    # #83: rules drawn around the numbers only, so the table holds no label; each page line
    # still reads "label figure figure". DW 600 at size 10: every character is 6 pt wide,
    # so the 8-character figures sit at x 80-128 and 134-182, inside the two ruled columns.
    lines = (
        ("营业收入 1,234.00 1,100.00", 165),
        ("研发费用 1,212.34 1,010.20", 191),
        ("营业成本 1,212.34 1,010.20", 217),
    )
    grid = Table(
        tuple(Cell(row, column, "") for row in (1, 2, 3) for column in (1, 2)),
        widths=(54, 54),
        heights=(26, 26, 26),
        x=77,
        top=160,
    )
    pdf = write_pdf(
        tmp_path / "unlabelled-grid.pdf",
        [Page(text=tuple(Text(line, 50, top) for line, top in lines), tables=(grid,))],
    )
    rows = table_rows(load_file(pdf))
    assert [body(row).split("\n")[0] for row in rows] == [
        "R1C1：1,234.00",
        "R2C1：1,212.34",
        "R3C1：1,212.34",
    ]
    assert "行名（取自整页同一行，未人工确认）：营业收入\n" in rows[0]["context_prefix"]
    # Rows two and three hold the same figures under different labels: no guess.
    assert all("行名" not in row["context_prefix"] for row in rows[1:])
    labelled = load_file(write_pdf(tmp_path / "labelled.pdf", [financial_table()]))
    assert all("行名" not in row["text"] for row in table_rows(labelled))
    # A note mark alone ties a row to no line, even where only one line would give a name:
    # "(2)" and "(3)" sit at x 80-98, inside the one ruled column.
    marks = Table((Cell(1, 1, ""), Cell(2, 1, "")), widths=(24,), heights=(26, 26), x=77, top=160)
    notes = (Text("应交税费 (2)", 50, 165), Text("预计负债 (3)", 50, 191))
    marked = table_rows(
        load_file(write_pdf(tmp_path / "marks.pdf", [Page(text=notes, tables=(marks,))]))
    )
    assert [body(row) for row in marked] == ["R1C1：(2)", "R2C1：(3)"]
    assert all("行名" not in row["text"] for row in marked)


@pytest.mark.parametrize("page", [rotated_table_page, cropped_table_page])
def test_rotation_and_crop_keep_raw_values_and_unrotated_absolute_cell_coordinates(tmp_path, page):
    result = load_file(write_pdf(tmp_path / "synthetic-coordinate-frame.pdf", [page()]))
    rows = {record["pdf_row"]: record for record in table_rows(result)}
    assert "1,234.00" in body(rows[3])
    original = next(
        cell for cell in json.loads(rows[3]["pdf_table_cells"]) if cell.get("text") == "1,234.00"
    )
    assert original["bbox"] == pytest.approx([215, 212, 335, 240])
    assert rows[3]["page"] == 1


def test_a_changed_unit_prevents_stitching_despite_matching_title_headers_and_geometry(tmp_path):
    first, second = continuation_pages()
    second = replace(
        second,
        text=tuple(
            replace(item, value=item.value.replace("单位：万元", "单位：元"))
            for item in second.text
        ),
    )
    result = load_file(write_pdf(tmp_path / "synthetic-unit-change.pdf", [first, second]))
    old, new = table_rows(result, page=1), table_rows(result, page=2)
    assert old and new and old[0]["pdf_table_id"] != new[0]["pdf_table_id"]
    assert all(context(row)["continued_from"] is None for row in new)


def test_a_paragraph_detected_as_a_header_stays_out_of_every_row_prefix(tmp_path):
    criteria = (
        "重大缺陷：一项内部控制缺陷单独或连同其他缺陷具备合理可能性导致不能及时防止或发现并纠正"
    )
    assert len(criteria) > MAX_HEADER_TEXT
    cells = (
        Cell(1, 1, "项目"),
        Cell(1, 2, criteria),
        Cell(2, 1, "利润总额"),
        Cell(2, 2, "1,234.00"),
    )
    page = Page(
        text=(Text("内部控制缺陷认定标准表", 50, 90, 12),),
        tables=(Table(cells, widths=(60, 500), heights=(26, 28)),),
    )
    result = load_file(write_pdf(tmp_path / "synthetic-text-table.pdf", [page]))
    row = next(record for record in table_rows(result) if record["pdf_row"] == 2)
    assert "C1：项目" in row["context_prefix"] and "C2" not in row["context_prefix"]
    assert "内部控制缺陷认定标准表" in row["context_prefix"] and "重大缺陷" not in row["text"]
    detected = context(row)["column_headers"]["2"]
    assert ["".join(item["text"].split()) for item in detected] == [criteria]


def test_row_prefix_stays_short_enough_for_every_chunk_to_carry_row_text(tmp_path):
    base = "类按照合同约定的结算条款确认收入并计入当期损益的金额说明" + "事项" * 10
    notes = [(name + base)[:MAX_HEADER_TEXT] for name in "甲乙丙丁戊己庚"]
    header_line = "候选表头（未人工确认）：C1：项目" + "".join(f"；C2：{note}" for note in notes)
    assert len(header_line) > MAX_PREFIX_TEXT
    cells = [Cell(1, 1, "项目", rowspan=7), Cell(8, 1, "营业收入"), Cell(8, 2, "1,234.00")]
    cells += [Cell(row, 2, note) for row, note in enumerate(notes, 1)]
    page = Page(
        text=(Text("合并利润表", 50, 90, 12), Text("单位：万元", 50, 120)),
        tables=(Table(tuple(cells), widths=(60, 500), heights=(26,) * 8),),
    )
    result = load_file(write_pdf(tmp_path / "synthetic-long-headers.pdf", [page]))
    row = next(record for record in table_rows(result) if record["pdf_row"] == 8)
    prefix = row["context_prefix"]
    assert len(prefix) <= MAX_PREFIX_TEXT
    assert "合并利润表" in prefix and "万元" in prefix and "候选表头" not in prefix
    assert len(context(row)["column_headers"]["2"]) == len(notes)
    chunks = make_chunks([row], CharacterTokenizer(), 8192)
    assert chunks and all(chunk["text"].startswith(prefix) for chunk in chunks)


def with_header(page, header):
    return replace(page, text=(Text(header, 50, 40),) + page.text)


def test_rows_carry_the_running_header_that_heads_most_pages(tmp_path):
    header = "自编示例股份有限公司 2025 年年度报告"
    pages = [with_header(plain_page(), header) for _ in range(3)]
    pages.append(with_header(financial_table(), header))
    result = load_file(write_pdf(tmp_path / "synthetic-running-header.pdf", pages))
    rows = table_rows(result)
    assert rows and all(
        row["context_prefix"].startswith(f"文档（页眉）：{header}\n") for row in rows
    )
    assert all(len(row["context_prefix"]) <= MAX_PREFIX_TEXT for row in rows)
    page = next(record for record in result.records if record["location"] == "第 4 页")
    assert page["text"].lstrip().startswith(header) and "文档（页眉）" not in page["text"]
    chunks = make_chunks(rows, CharacterTokenizer(), 8192)
    assert all(chunk["text"].startswith("文档（页眉）：") for chunk in chunks)


@pytest.mark.parametrize(
    "headers",
    [
        ("自编甲公司 2025 年年度报告", "自编乙公司 2025 年年度报告", "自编丙公司 2025 年年度报告"),
        ("2025", "2025", "2025"),  # A repeated number names nothing.
    ],
)
def test_no_document_line_without_a_named_header_on_most_pages(tmp_path, headers):
    pages = [with_header(plain_page(), header) for header in headers[:2]]
    pages.append(with_header(financial_table(), headers[2]))
    result = load_file(write_pdf(tmp_path / "synthetic-no-running-header.pdf", pages))
    rows = table_rows(result)
    assert rows and all("文档（页眉）" not in row["context_prefix"] for row in rows)
