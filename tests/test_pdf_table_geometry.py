"""Physical PDF grids from self-authored files; no external samples or models."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pdfplumber
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pdf_table_fixtures import (
    Page,
    Table,
    aligned_prose_page,
    financial_table,
    plain_page,
    write_pdf,
)

from kb_agent.ingestion import pdf_table_geometry as geometry
from kb_agent.ingestion.load_documents import DocumentLoadError


def test_ruled_grid_preserves_merged_origins_and_original_numeric_strings(tmp_path):
    path = write_pdf(tmp_path / "synthetic-grid.pdf", [financial_table()])
    with pdfplumber.open(path) as document:
        tables = geometry.find_page_tables(document.pages[0])
    assert len(tables) == 1
    table = tables[0]
    assert table["page"] == table["number"] == 1
    assert table["strategy"] == "lines"
    assert (table["rows"], table["columns"]) == (4, 3)
    assert len(table["cells"]) == 10
    first = table["cells"][table["grid"][0][0]]
    assert first["text"] == "项目"
    assert (first["row_span"], first["column_span"]) == (2, 1)
    assert table["grid"][0][0] == table["grid"][1][0]
    top = table["cells"][table["grid"][0][1]]
    assert top["text"] == "本期与上期金额"
    assert top["column_span"] == 2
    assert table["grid"][0][1] == table["grid"][0][2]
    assert {cell["text"] for cell in table["cells"]} >= {"1,234.00", "12.3400"}
    assert table["bbox"] == [50.0, 160.0, 455.0, 268.0]


def test_unruled_financial_text_is_explicitly_heuristic_not_merged(tmp_path):
    path = write_pdf(tmp_path / "synthetic-aligned.pdf", [financial_table(ruled=False)])
    with pdfplumber.open(path) as document:
        tables = geometry.find_page_tables(document.pages[0])
    assert len(tables) == 1
    table = tables[0]
    assert table["strategy"] == "text"
    assert {cell["text"] for cell in table["cells"]} >= {"1,234.00", "12.3400"}
    assert all(cell["row_span"] == cell["column_span"] == 1 for cell in table["cells"])


def test_separate_ruled_and_unruled_tables_are_sorted_without_duplicate_text_grid(tmp_path):
    first = financial_table()
    other = financial_table(ruled=False, second_page=True).tables[0]
    second = Table(other.cells, other.widths, other.heights, other.x, top=400, ruled=False)
    path = write_pdf(tmp_path / "synthetic-two-tables.pdf", [Page(tables=(*first.tables, second))])
    with pdfplumber.open(path) as document:
        tables = geometry.find_page_tables(document.pages[0])
    assert [table["number"] for table in tables] == [1, 2]
    assert [table["strategy"] for table in tables] == ["lines", "text"]
    assert "营业收入" in {cell["text"] for cell in tables[0]["cells"]}
    assert "营业成本" in {cell["text"] for cell in tables[1]["cells"]}


@pytest.mark.parametrize("page", [plain_page(), aligned_prose_page()])
def test_plain_or_aligned_prose_does_not_become_a_financial_table(tmp_path, page):
    path = write_pdf(tmp_path / "synthetic-prose.pdf", [page])
    with pdfplumber.open(path) as document:
        assert geometry.find_page_tables(document.pages[0]) == []


def fake_table(cells):
    return SimpleNamespace(
        page=SimpleNamespace(page_number=1, bbox=(0, 0, 100, 100), chars=[]), cells=cells
    )


def test_true_grid_holes_are_distinct_from_merged_coverage():
    table = geometry.normalize_table(
        fake_table([(0, 0, 20, 10), (20, 0, 30, 20), (0, 10, 10, 20)]),
        strategy="lines",
    )
    assert table["grid"] == [[0, 0, 1], [2, None, 1]]
    assert len(table["cells"]) == 3
    assert table["cells"][0]["column_span"] == 2
    assert table["cells"][1]["row_span"] == 2


@pytest.mark.parametrize(
    "cells",
    [
        [(0, 0, 20, 20), (10, 0, 30, 20)],
        [(0, 0, 20, 20), (0, 0, 20, 20)],
        [(0, 0, 0, 20)],
        [(float("nan"), 0, 20, 20)],
        [(-1, 0, 20, 20)],
    ],
)
def test_ambiguous_or_invalid_physical_geometry_is_rejected(cells):
    with pytest.raises(DocumentLoadError) as caught:
        geometry.normalize_table(fake_table(cells), strategy="lines")
    assert caught.value.code == "pdf_structure_error"


def test_cell_and_grid_limits_reject_instead_of_truncating(monkeypatch):
    table = fake_table([(0, 0, 10, 10), (10, 0, 20, 10)])
    monkeypatch.setattr(geometry, "MAX_TABLE_CELLS", 1)
    with pytest.raises(DocumentLoadError) as caught:
        geometry.normalize_table(table, strategy="lines")
    assert caught.value.code == "file_size_limit"
    monkeypatch.setattr(geometry, "MAX_TABLE_CELLS", 10)
    monkeypatch.setattr(geometry, "MAX_GRID_CELLS", 1)
    with pytest.raises(DocumentLoadError) as caught:
        geometry.normalize_table(table, strategy="lines")
    assert caught.value.code == "file_size_limit"


def test_page_limits_stop_before_table_finder(monkeypatch):
    page = SimpleNamespace(chars=[{}], edges=[])
    monkeypatch.setattr(geometry, "MAX_PAGE_CHARACTERS", 0)
    with pytest.raises(DocumentLoadError) as caught:
        geometry.find_page_tables(page)
    assert caught.value.code == "file_size_limit"


def test_edge_limit_stops_before_table_finder(monkeypatch):
    page = SimpleNamespace(chars=[], edges=[{}])
    monkeypatch.setattr(geometry, "MAX_RAW_PAGE_EDGES", 0)
    with pytest.raises(DocumentLoadError) as caught:
        geometry.find_page_tables(page)
    assert caught.value.code == "file_size_limit"


def test_invalid_character_coordinates_are_anonymous_structure_errors():
    table = fake_table([(0, 0, 20, 20)])
    table.page.chars = [{"text": "SYNTHETIC-NOT-FOR-ERROR"}]
    with pytest.raises(DocumentLoadError) as caught:
        geometry.normalize_table(table, strategy="lines")
    assert caught.value.code == "pdf_structure_error"
    assert "SYNTHETIC" not in str(caught.value)


def test_short_rectangle_fragments_do_not_consume_effective_table_edge_budget(tmp_path):
    from pdfplumber.utils import rect_to_edges

    path = write_pdf(tmp_path / "synthetic-short-rectangles.pdf", [financial_table()])
    with pdfplumber.open(path) as document:
        page = document.pages[0]
        edges = list(page.edges)
        for index in range(1_300):
            edges.extend(
                rect_to_edges(
                    dict(
                        object_type="rect",
                        x0=10.0,
                        x1=10.1,
                        top=10.0 + index * 0.1,
                        bottom=10.1 + index * 0.1,
                        y0=781.9 - index * 0.1,
                        y1=782.0 - index * 0.1,
                        width=0.1,
                        height=0.1,
                        doctop=10.0 + index * 0.1,
                    )
                )
            )
        page._edges = edges
        assert len(page.edges) > geometry.MAX_PAGE_EDGES
        assert len(page.edges) < geometry.MAX_RAW_PAGE_EDGES
        tables = geometry.find_page_tables(page)
    assert len(tables) == 1
    assert tables[0]["strategy"] == "lines"
    assert "1,234.00" in {cell["text"] for cell in tables[0]["cells"]}


def test_actual_effective_edge_limit_still_rejects_before_intersections(tmp_path, monkeypatch):
    path = write_pdf(tmp_path / "synthetic-budget.pdf", [financial_table()])
    monkeypatch.setattr(geometry, "MAX_PAGE_EDGES", 0)
    monkeypatch.setattr(
        geometry,
        "edges_to_intersections",
        lambda *args, **kwargs: pytest.fail("effective edge budget must precede intersections"),
    )
    with pdfplumber.open(path) as document, pytest.raises(DocumentLoadError) as caught:
        geometry.find_page_tables(document.pages[0])
    assert caught.value.code == "file_size_limit"


def test_axis_pair_budget_is_independent_of_total_effective_edge_count(monkeypatch):
    monkeypatch.setattr(geometry, "MAX_INTERSECTION_PAIRS", 3)
    edges = [dict(orientation=orientation) for orientation in ("h", "h", "v", "v")]
    assert len(edges) < geometry.MAX_PAGE_EDGES
    with pytest.raises(DocumentLoadError) as caught:
        geometry._bounded_edges(edges)
    assert caught.value.code == "file_size_limit"


def test_text_strategy_effective_edges_share_the_intersection_budget(tmp_path, monkeypatch):
    path = write_pdf(tmp_path / "synthetic-text-budget.pdf", [financial_table(ruled=False)])
    monkeypatch.setattr(geometry, "MAX_INTERSECTION_PAIRS", 0)
    with pdfplumber.open(path) as document, pytest.raises(DocumentLoadError) as caught:
        geometry.find_page_tables(document.pages[0])
    assert caught.value.code == "file_size_limit"


def test_text_word_budget_precedes_virtual_edge_construction(tmp_path, monkeypatch):
    path = write_pdf(tmp_path / "synthetic-word-budget.pdf", [financial_table(ruled=False)])
    monkeypatch.setattr(geometry, "MAX_PAGE_WORDS", 0)
    with pdfplumber.open(path) as document, pytest.raises(DocumentLoadError) as caught:
        geometry.find_page_tables(document.pages[0])
    assert caught.value.code == "file_size_limit"


def test_actual_intersections_are_bounded_before_cell_grouping(tmp_path, monkeypatch):
    path = write_pdf(tmp_path / "synthetic-intersection-budget.pdf", [financial_table()])
    monkeypatch.setattr(geometry, "MAX_PAGE_INTERSECTIONS", 0)
    monkeypatch.setattr(
        geometry,
        "intersections_to_cells",
        lambda *args: pytest.fail("intersection budget must precede cell grouping"),
    )
    with pdfplumber.open(path) as document, pytest.raises(DocumentLoadError) as caught:
        geometry.find_page_tables(document.pages[0])
    assert caught.value.code == "file_size_limit"
