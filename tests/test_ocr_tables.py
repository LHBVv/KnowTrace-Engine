"""Tables on pages read by OCR (#89): cells, the band check, and the PDF reader's rows.

Stand-in OCR and table engines replace RapidOCR, RapidLayout and RapidTable, so no OCR
package or model is needed; the pages are still rendered by the real PDFium.
"""

import sys
from pathlib import Path

import pytest
from test_pdf_ocr import StandInEngine, box, scanned_middle_page

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pydantic import ValidationError

from kb_agent.config import LocalSettings
from kb_agent.ingestion import import_pipeline, ocr, ocr_tables, pdf_documents
from kb_agent.ingestion.load_documents import DocumentLoadError, load_file
from kb_agent.ingestion.ocr_tables import Cell, ImageTable, cells_from, misaligned


def line(text, left, top, width=120, height=20):
    return ocr.OcrLine(text, 0.99, box(left, top, width, height))


def cell(row, column, text, **spans):
    return Cell(row, column, spans.get("rows", 1), spans.get("columns", 1), (0, 0, 1, 1), text)


def table(*cells):
    return ImageTable(
        box=(50, 250, 600, 450),
        rows=max(c.row + c.row_span - 1 for c in cells),
        columns=max(c.column + c.column_span - 1 for c in cells),
        cells=tuple(cells),
    )


def test_cells_come_from_the_html_logic_points_and_boxes_in_order():
    html = (
        '<html><body><table><tr><td colspan="2">表名</td></tr>'
        "<tr><td>营业收入</td><td>1,234.00</td></tr></table></body></html>"
    )
    logic = [[0, 0, 0, 1], [1, 1, 0, 0], [1, 1, 1, 1]]
    boxes = [
        [0, 0, 100, 0, 100, 10, 0, 10],
        [0, 12, 50, 12, 50, 22, 0, 22],
        [50, 12, 100, 12, 100, 22, 50, 22],
    ]
    cells = cells_from(html, logic, boxes, offset=(10, 100))
    assert [(c.row, c.column, c.row_span, c.column_span, c.text) for c in cells] == [
        (1, 1, 1, 2, "表名"),
        (2, 1, 1, 1, "营业收入"),
        (2, 2, 1, 1, "1,234.00"),
    ]
    assert cells[2].box == (60.0, 112.0, 110.0, 122.0)
    assert cells_from(html, logic[:2], boxes) is None  # counts disagree
    assert cells_from(html, [[1, 0, 0, 0], *logic[1:]], boxes) is None  # last row before first


def test_a_row_whose_figures_share_the_name_s_line_passes():
    lines = [line("营业收入", 60, 300), line("1,234.00", 300, 302)]
    assert misaligned(table(cell(1, 1, "营业收入"), cell(1, 2, "1,234.00")), lines) == set()


def test_a_figure_from_the_row_above_fails_its_row_only():
    # The lower half drifted: 营业成本 stands with a figure printed on 营业收入's line.
    lines = [
        line("营业收入", 60, 300),
        line("1,234.00", 300, 300),
        line("营业成本", 60, 340),
        line("567.00", 300, 380),
    ]
    found = table(
        cell(1, 1, "营业收入"),
        cell(1, 2, "1,234.00"),
        cell(2, 1, "营业成本"),
        cell(2, 2, "1,234.00"),
    )
    assert misaligned(found, lines) == {2}


def test_a_name_wrapped_over_two_lines_spans_both():
    lines = [
        line("福鼎时代锂离子电池生产基", 60, 300),
        line("地项目", 60, 322),
        line("15,200,000", 300, 311),
    ]
    found = table(cell(1, 1, "福鼎时代锂离子电池生产基 地项目"), cell(1, 2, "15,200,000"))
    assert misaligned(found, lines) == set()


def test_each_figure_line_of_a_cell_is_checked_on_its_own():
    # One cell took two rows' figures: "465.43%" belongs to the row above.
    lines = [line("资本化比例", 60, 340), line("465.43%", 300, 300), line("6.83%", 300, 340)]
    found = table(cell(1, 1, "资本化比例"), cell(1, 2, "465.43% 6.83%"))
    assert misaligned(found, lines) == {1}


def test_unmatched_names_or_figures_fail_and_rows_pairing_nothing_are_not_checked():
    lines = [line("营业收入", 60, 300)]
    found = table(
        cell(1, 1, "营业收入"),
        cell(1, 2, "9,999.00"),  # no OCR line holds it
        cell(2, 1, "项目"),
        cell(2, 2, "本期"),  # a header row: no figure
        cell(3, 1, "1,000.00"),  # no name
        cell(4, 1, "跨两行的名称", rows=2),
        cell(4, 2, "2,000.00"),
    )
    assert misaligned(found, lines) == {1}


class StandInTables:
    """Returns one 2x2 table; row 2's figure is printed on row 3's line."""

    def __init__(self, fail=False):
        self.fail, self.calls = fail, 0

    def read(self, image, lines):
        self.calls += 1
        if self.fail:
            raise RuntimeError("synthetic unsafe marker")
        return [
            table(
                cell(1, 1, "营业收入"),
                cell(1, 2, "1,234.00"),
                cell(2, 1, "营业成本"),
                cell(2, 2, "567.00"),
            )
        ]


TABLE_LINES = [
    line("自编扫描页标题", 60, 100),
    line("单位：元", 60, 230),
    line("营业收入", 60, 300),
    line("1,234.00", 300, 300),
    line("营业成本", 60, 340),
    line("567.00", 300, 380),
]


@pytest.fixture
def engines(monkeypatch):
    stand_in, tables = StandInEngine(lines=TABLE_LINES), StandInTables()
    monkeypatch.setattr(ocr, "engine", lambda name, *, threads: stand_in)
    monkeypatch.setattr(ocr_tables, "engine", lambda name, *, model_path, threads: tables)
    return tables


def settings(tmp_path, **values):
    model = tmp_path / "slanet-plus.onnx"
    model.write_bytes(b"stand-in")
    return LocalSettings(
        data_dir=tmp_path / "data",
        ocr="rapidocr",
        ocr_tables="rapidtable",
        ocr_table_model=model,
        **values,
    )


def test_a_scanned_page_keeps_its_aligned_rows_marked_as_read_from_the_image(tmp_path, engines):
    result = load_file(scanned_middle_page(tmp_path / "scan.pdf"), settings=settings(tmp_path))
    rows = [r for r in result.records if r.get("pdf_table_strategy") == "ocr-rapidtable"]
    assert [r["pdf_row"] for r in rows] == [1]  # row 2 is not on its name's line
    assert rows[0]["page"] == 2 and rows[0]["location"] == "第 2 页，表 1，R1C1:R1C2"
    assert rows[0]["text"].startswith(pdf_documents.OCR_TABLE_SOURCE + "\n")
    assert "单位：元" in rows[0]["text"]  # the caption above the table, read as for a digital one
    assert rows[0]["text"].endswith("R1C1：营业收入\nR1C2：1,234.00")
    assert rows[0]["pdf_table_id"] == "ocr-table-p0002-1"
    diagnostics = result.diagnostics
    assert (diagnostics["pdf_ocr_tables"], diagnostics["pdf_ocr_table_rows_dropped"]) == (1, 1)
    assert "1 行图片表格的行名与数字不在图上同一行" in result.note
    # The page's OCR text keeps every line, the dropped row's too.
    page = next(r for r in result.records if r["location"] == "第 2 页")
    assert "营业成本" in page["text"] and "567.00" in page["text"]


def test_a_table_engine_failure_keeps_the_page_text_and_counts(tmp_path, engines, monkeypatch):
    monkeypatch.setattr(
        ocr_tables, "engine", lambda name, *, model_path, threads: StandInTables(True)
    )
    result = load_file(scanned_middle_page(tmp_path / "scan.pdf"), settings=settings(tmp_path))
    assert not any(r.get("pdf_table_strategy") == "ocr-rapidtable" for r in result.records)
    assert result.diagnostics["pdf_ocr_table_pages_failed"] == 1
    assert any(r["location"] == "第 2 页" for r in result.records)


def test_with_tables_off_nothing_changes_and_no_table_engine_starts(tmp_path, engines, monkeypatch):
    monkeypatch.setattr(ocr_tables, "engine", lambda *a, **k: pytest.fail("table engine started"))
    result = load_file(
        scanned_middle_page(tmp_path / "scan.pdf"),
        settings=LocalSettings(data_dir=tmp_path / "data", ocr="rapidocr"),
    )
    assert not any(key.startswith("pdf_ocr_table") for key in result.diagnostics)
    assert "pdf_ocr_tables" not in result.diagnostics


def test_an_engine_that_cannot_start_fails_the_document_like_ocr(tmp_path, engines, monkeypatch):
    def unavailable(name, *, model_path, threads):
        raise ocr_tables.TablesUnavailable("models")

    monkeypatch.setattr(ocr_tables, "engine", unavailable)
    with pytest.raises(DocumentLoadError) as caught:
        load_file(scanned_middle_page(tmp_path / "scan.pdf"), settings=settings(tmp_path))
    assert caught.value.code == "ocr_unavailable"


def test_the_fingerprint_names_the_table_engine_only_while_it_reads(tmp_path):
    with_ocr = import_pipeline.parser_version(LocalSettings(data_dir=tmp_path, ocr="rapidocr"))
    with_tables = import_pipeline.parser_version(settings(tmp_path))
    assert with_tables == f"{with_ocr}:{ocr_tables.FINGERPRINTS['rapidtable']}"


def test_tables_need_ocr_and_a_model(tmp_path):
    with pytest.raises(ValidationError):
        LocalSettings(
            data_dir=tmp_path, ocr="off", ocr_tables="rapidtable", ocr_table_model=tmp_path / "m"
        )
    with pytest.raises(ValidationError):
        LocalSettings(data_dir=tmp_path, ocr="rapidocr", ocr_tables="rapidtable")


def test_a_real_engine_refuses_a_model_whose_hash_is_not_slanet_plus(tmp_path):
    pytest.importorskip("rapid_table")
    model = tmp_path / "slanet-plus.onnx"
    model.write_bytes(b"not the model")
    with pytest.raises(ocr_tables.TablesUnavailable) as caught:
        ocr_tables.RapidTables(model_path=model, threads=1)
    assert caught.value.reason == "models"
