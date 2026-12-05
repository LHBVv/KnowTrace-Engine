"""Borderless tables on text-layer pages (#89 step 2): found by layout, read from the words.

A stand-in replaces RapidLayout and RapidTable: it reads the words it is given (the page's
own, in image pixels) into rows by their lines, so no OCR package or model is needed; the
pages are still rendered by the real PDFium and read by the real pdfplumber.
"""

import sys
from pathlib import Path

import pytest
from pdf_table_fixtures import Page, Text, financial_table, write_pdf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pydantic import ValidationError

from kb_agent.config import LocalSettings
from kb_agent.ingestion import import_pipeline, ocr_tables, pdf_documents
from kb_agent.ingestion.load_documents import load_file
from kb_agent.ingestion.ocr_tables import Cell, ImageTable

# A borderless table with no header cue: pdfplumber's text strategy does not take it.
ROWS = (
    ("原材料", "24,609", "1,397"),
    ("在产品", "55,798", "819"),
    ("库存商品", "110,525", "2,822"),
)


def borderless(top=330, extra=()):
    return Page(
        text=(
            Text("自编存货明细", 50, 300, 12),
            *(
                Text(value, x, top + 26 * row)
                for row, values in enumerate(ROWS)
                for x, value in zip((50, 225, 345), values, strict=True)
            ),
            *extra,
        )
    )


def rows_of(lines):
    """Lines grouped into rows by their vertical centre, each row left to right."""
    rows = []
    for line in sorted(lines, key=lambda item: (sum(y for _, y in item.box), item.box[0][0])):
        centre = sum(y for _, y in line.box) / 4
        if rows and abs(rows[-1][0] - centre) < 5:
            rows[-1][1].append(line)
        else:
            rows.append([centre, [line]])
    return [sorted(row, key=lambda item: item.box[0][0]) for _, row in rows]


def span(lines):
    xs = [x for line in lines for x, _ in line.box]
    ys = [y for line in lines for _, y in line.box]
    return (min(xs), min(ys), max(xs), max(ys))


class StandIn:
    """One table over the given words; ``swap`` exchanges rows 2 and 3's figure texts (a
    drift), ``region`` replaces the table's box (in points) to test covered regions."""

    def __init__(self, *, swap=False, region=None, skip_title=True):
        self.swap, self.region, self.skip_title, self.calls = swap, region, skip_title, 0

    def read(self, image, lines):
        self.calls += 1
        used = [w for w in lines if not (self.skip_title and w.text == "自编存货明细")]
        if not used:
            return []
        rows = rows_of(used)
        texts = [[w.text for w in row] for row in rows]
        if self.swap and len(texts) >= 3:
            texts[1][1:], texts[2][1:] = texts[2][1:], texts[1][1:]
        cells = tuple(
            Cell(r + 1, c + 1, 1, 1, span([line]), texts[r][c])
            for r, row in enumerate(rows)
            for c, line in enumerate(row)
        )
        box = span(used)
        if self.region is not None:
            per_point = image.width / 612
            box = tuple(v * per_point for v in self.region)
        return [ImageTable(box, len(rows), max(len(row) for row in rows), cells)]


@pytest.fixture
def stand_in(monkeypatch):
    engine = StandIn()
    monkeypatch.setattr(ocr_tables, "engine", lambda name, *, model_path, threads: engine)
    return engine


def settings(tmp_path, **values):
    model = tmp_path / "slanet-plus.onnx"
    model.write_bytes(b"stand-in")
    return LocalSettings(
        data_dir=tmp_path / "data", layout_tables="rapidtable", ocr_table_model=model, **values
    )


def layout_rows(result):
    return [r for r in result.records if r.get("pdf_table_strategy") == "layout-rapidtable"]


def test_a_borderless_table_pdfplumber_missed_becomes_rows_marked_as_layout(tmp_path, stand_in):
    path = write_pdf(tmp_path / "a.pdf", [borderless()])
    assert not [r for r in load_file(path).records if "pdf_table_id" in r]  # pdfplumber: none
    result = load_file(path, settings=settings(tmp_path))
    rows = layout_rows(result)
    assert [r["pdf_row"] for r in rows] == [1, 2, 3]
    assert rows[0]["text"].startswith(pdf_documents.LAYOUT_TABLE_SOURCE + "\n")
    assert rows[0]["text"].endswith("R1C1：原材料\nR1C2：24,609\nR1C3：1,397")
    assert rows[0]["pdf_table_id"] == "layout-table-p0001-1"
    assert result.diagnostics["pdf_layout_tables"] == 1
    assert "1 张 pdfplumber 没找到的无框表格" in result.note
    # The page text is still there, as before.
    assert any(r["location"] == "第 1 页" and "原材料" in r["text"] for r in result.records)


def test_a_drifted_row_pair_is_dropped_and_the_rest_kept(tmp_path, stand_in):
    stand_in.swap = True
    result = load_file(write_pdf(tmp_path / "a.pdf", [borderless()]), settings=settings(tmp_path))
    assert [r["pdf_row"] for r in layout_rows(result)] == [1]
    assert result.diagnostics["pdf_layout_table_rows_dropped"] == 2


def test_a_region_pairing_fewer_than_two_rows_is_not_a_table(tmp_path, stand_in):
    page = Page(text=(Text("十一、金融工具", 50, 300, 12), Text("11.4 金融负债的分类", 50, 330)))
    result = load_file(write_pdf(tmp_path / "a.pdf", [page]), settings=settings(tmp_path))
    assert not layout_rows(result)
    assert result.diagnostics["pdf_layout_tables_rejected"] == 1


def test_a_numbered_check_box_list_is_not_a_table(tmp_path, stand_in):
    # 11/02, a 2025 annual report: "(2). 重要合营企业……" over "□适用 √不适用", twice.
    page = Page(
        text=tuple(
            Text(value, x, 330 + 26 * row)
            for row, values in enumerate(
                (
                    ("(2).", "重要合营企业的主要财务信息"),
                    ("□适用", "√不适用"),
                    ("(3).", "重要联营企业的主要财务信息"),
                )
            )
            for x, value in zip((50, 120), values, strict=True)
        )
    )
    result = load_file(write_pdf(tmp_path / "a.pdf", [page]), settings=settings(tmp_path))
    assert not layout_rows(result) and result.diagnostics["pdf_layout_tables_rejected"] == 1


def test_a_table_pdfplumber_found_is_neither_read_twice_nor_kept(tmp_path, stand_in):
    # The ruled table's words are left out of what the engine reads; a region over it is
    # counted as covered and skipped.
    ruled = financial_table()
    page = Page(text=ruled.text, tables=ruled.tables)
    result = load_file(write_pdf(tmp_path / "a.pdf", [page]), settings=settings(tmp_path))
    assert not layout_rows(result)
    stand_in.region, stand_in.skip_title = (50, 160, 455, 268), False
    result = load_file(write_pdf(tmp_path / "b.pdf", [page]), settings=settings(tmp_path))
    assert not layout_rows(result) and result.diagnostics["pdf_layout_tables_covered"] == 1
    digital = [r for r in result.records if r.get("pdf_table_strategy") in ("lines", "text")]
    assert digital and all(
        "营业收入" not in r.get("context_prefix", "") for r in layout_rows(result)
    )


def test_rotated_pages_are_skipped_and_failures_only_count(tmp_path, stand_in, monkeypatch):
    rotated = Page(text=borderless().text, rotation=90)
    result = load_file(write_pdf(tmp_path / "a.pdf", [rotated]), settings=settings(tmp_path))
    assert result.diagnostics["pdf_layout_table_pages_skipped"] == 1 and not stand_in.calls

    def broken(image, lines):
        raise RuntimeError("synthetic unsafe marker")

    monkeypatch.setattr(stand_in, "read", broken)
    result = load_file(write_pdf(tmp_path / "b.pdf", [borderless()]), settings=settings(tmp_path))
    assert result.diagnostics["pdf_layout_table_pages_failed"] == 1 and not layout_rows(result)


def test_off_changes_nothing_and_starts_no_engine(tmp_path, monkeypatch):
    monkeypatch.setattr(ocr_tables, "engine", lambda *a, **k: pytest.fail("engine started"))
    result = load_file(
        write_pdf(tmp_path / "a.pdf", [borderless()]), settings=LocalSettings(data_dir=tmp_path)
    )
    assert not layout_rows(result) and not any("layout" in k for k in result.diagnostics)


def test_the_page_check_runs_before_each_page_the_layout_reads(tmp_path, stand_in):
    events = []
    load_file(
        write_pdf(tmp_path / "a.pdf", [borderless(), borderless()]),
        settings=settings(tmp_path),
        page_check=lambda: events.append("page"),
    )
    assert events == ["page", "page"]


def test_the_fingerprint_names_layout_tables_only_while_on(tmp_path):
    off = import_pipeline.parser_version(LocalSettings(data_dir=tmp_path))
    on = import_pipeline.parser_version(settings(tmp_path))
    assert on == f"{off}:{ocr_tables.LAYOUT_FINGERPRINTS['rapidtable']}"
    with pytest.raises(ValidationError):
        LocalSettings(data_dir=tmp_path, layout_tables="rapidtable")
