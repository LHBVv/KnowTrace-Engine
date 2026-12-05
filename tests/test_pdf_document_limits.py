"""Table budgets degrade locally; unreadable documents still fail as a whole."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pdfplumber
import pytest
from pdf_table_fixtures import continuation_pages, financial_table, write_pdf
from pypdf import PdfWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.ingestion import pdf_documents
from kb_agent.ingestion.load_documents import DocumentLoadError, load_file


@pytest.mark.parametrize(
    "bound", ["MAX_DOCUMENT_GRID", "MAX_DOCUMENT_CELLS", "MAX_TABLE_ROWS", "MAX_TABLE_TEXT"]
)
def test_aggregate_limits_keep_complete_earlier_tables_and_all_plain_pages(
    tmp_path, monkeypatch, bound
):
    path = write_pdf(tmp_path / "synthetic-bounded-table.pdf", [financial_table()] * 3)
    # The same document parsed without a budget: rows share its running-header line.
    unbounded = load_file(path)
    expected_rows = [
        record for record in unbounded.records if "pdf_table_id" in record and record["page"] == 1
    ]
    limit = {
        "MAX_DOCUMENT_GRID": 12,
        "MAX_DOCUMENT_CELLS": 10,
        "MAX_TABLE_ROWS": 4,
        "MAX_TABLE_TEXT": sum(len(record["text"]) for record in expected_rows),
    }[bound]
    monkeypatch.setattr(pdf_documents, bound, limit)
    original = pdf_documents._page_tables
    detected_pages = []

    def observed_page(page, *, physical_page, rotation):
        detected_pages.append(physical_page)
        return original(page, physical_page=physical_page, rotation=rotation)

    monkeypatch.setattr(pdf_documents, "_page_tables", observed_page)

    result = load_file(path)

    assert detected_pages == [1, 2]
    plain = [record for record in result.records if "pdf_table_id" not in record]
    rows = [record for record in result.records if "pdf_table_id" in record]
    assert [record["page"] for record in plain] == [1, 2, 3]
    assert all("合并利润表" in record["text"] for record in plain)
    assert [(record["page"], record["pdf_row"]) for record in rows] == [
        (1, 1),
        (1, 2),
        (1, 3),
        (1, 4),
    ]
    assert [record["text"] for record in rows] == [record["text"] for record in expected_rows]
    assert (result.total_units, result.skipped_units) == (3, 0)
    assert result.diagnostics["pdf_tables"] == 1
    assert result.diagnostics["pdf_table_rows"] == 4
    assert result.diagnostics["pdf_table_pages"] == 1
    assert result.diagnostics["pdf_table_continuations"] == 0
    assert result.diagnostics["pdf_table_pages_skipped"] == 2
    assert result.diagnostics["pdf_table_pages_skipped_document_limit"] == 2
    assert result.diagnostics["pdf_table_document_limit_reached"] == 1
    assert all(
        result.diagnostics[key] == 0
        for key in (
            "pdf_table_pages_skipped_structure_error",
            "pdf_table_pages_skipped_resource_limit",
            "pdf_table_pages_skipped_parser_error",
        )
    )


def test_budget_before_first_table_preserves_plain_text_without_placeholder_rows(
    tmp_path, monkeypatch
):
    path = write_pdf(tmp_path / "synthetic-no-table-budget.pdf", [financial_table()])
    monkeypatch.setattr(pdf_documents, "MAX_TABLE_ROWS", 1)
    result = load_file(path)
    assert len(result.records) == 1
    assert result.records[0]["location"] == "第 1 页"
    assert "1,234.00" in result.records[0]["text"]
    assert result.diagnostics["pdf_tables"] == result.diagnostics["pdf_table_rows"] == 0
    assert result.diagnostics["pdf_table_pages_skipped_document_limit"] == 1


def test_retained_table_does_not_link_to_a_continuation_dropped_by_budget(tmp_path, monkeypatch):
    path = write_pdf(tmp_path / "synthetic-bounded-continuation.pdf", continuation_pages())
    monkeypatch.setattr(pdf_documents, "MAX_TABLE_ROWS", 4)
    result = load_file(path)
    rows = [record for record in result.records if "pdf_table_id" in record]
    assert len(rows) == 4
    assert all(record["page"] == 1 for record in rows)
    assert all(json.loads(record["pdf_table_context"])["table_pages"] == [1] for record in rows)
    assert result.diagnostics["pdf_table_continuations"] == 0


def test_encrypted_pdf_never_enters_the_table_reader(tmp_path):
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.encrypt("synthetic-password")
    path = tmp_path / "synthetic-encrypted.pdf"
    writer.write(path)
    with (
        patch.object(
            pdfplumber, "open", side_effect=AssertionError("encrypted source parsed")
        ) as open_pdf,
        pytest.raises(DocumentLoadError) as caught,
    ):
        load_file(path)
    assert caught.value.code == "encrypted_pdf"
    open_pdf.assert_not_called()
