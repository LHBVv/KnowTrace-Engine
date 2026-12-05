"""Self-authored PDFs keep normal evidence when optional table extraction fails."""

import socket
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pdfplumber
import pytest
from pdf_table_fixtures import financial_table, write_pdf
from pypdf import PageObject

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.ingestion import pdf_documents, pdf_table_geometry
from kb_agent.ingestion.load_documents import DocumentLoadError, load_file


def _three_pages(path):
    return write_pdf(path, [financial_table(title=f"自编第 {page} 页利润表") for page in (1, 2, 3)])


def _assert_middle_table_skipped(result, reason):
    plain = [record for record in result.records if "pdf_table_id" not in record]
    rows = [record for record in result.records if "pdf_table_id" in record]
    assert [record["page"] for record in plain] == [1, 2, 3]
    assert all(f"自编第 {page} 页利润表" in plain[page - 1]["text"] for page in (1, 2, 3))
    assert {record["page"] for record in rows} == {1, 3}
    assert len(rows) == 8
    assert (result.total_units, result.skipped_units) == (3, 0)
    assert result.diagnostics["pdf_tables"] == 2
    assert result.diagnostics["pdf_table_rows"] == 8
    assert result.diagnostics["pdf_table_pages"] == 2
    assert result.diagnostics["pdf_table_continuations"] == 0
    assert result.diagnostics["pdf_table_pages_skipped"] == 1
    for category in ("structure_error", "resource_limit", "parser_error", "document_limit"):
        assert result.diagnostics[f"pdf_table_pages_skipped_{category}"] == (category == reason)
    assert result.diagnostics["pdf_table_document_limit_reached"] == 0
    assert "1" in result.note and "跳过" in result.note


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (
            DocumentLoadError("synthetic unsafe marker", code="pdf_structure_error"),
            "structure_error",
        ),
        (RuntimeError("synthetic unsafe marker"), "parser_error"),
    ],
)
def test_bad_middle_page_tables_do_not_discard_plain_text_or_other_tables(
    tmp_path, monkeypatch, capsys, error, reason
):
    path = _three_pages(tmp_path / "synthetic-page-failure.pdf")
    original = pdf_documents.find_page_tables

    def faulty_page(page):
        if page.page_number == 2:
            print("synthetic unsafe marker")
            raise error
        return original(page)

    monkeypatch.setattr(pdf_documents, "find_page_tables", faulty_page)
    with patch.object(socket, "create_connection", side_effect=AssertionError("network forbidden")):
        result = load_file(path)
    _assert_middle_table_skipped(result, reason)
    assert "synthetic unsafe marker" not in repr(result)
    assert capsys.readouterr() == ("", "")


def test_middle_page_table_limit_does_not_disable_later_pages(tmp_path, monkeypatch):
    pages = [financial_table(title=f"自编第 {page} 页利润表") for page in (1, 2, 3)]
    pages[1] = replace(pages[1], tables=pages[1].tables + (replace(pages[1].tables[0], top=400),))
    path = write_pdf(tmp_path / "synthetic-page-limit.pdf", pages)
    monkeypatch.setattr(pdf_table_geometry, "MAX_TABLES_PER_PAGE", 1)

    result = load_file(path)

    _assert_middle_table_skipped(result, "resource_limit")


def test_non_table_document_error_is_not_downgraded(tmp_path, monkeypatch):
    path = _three_pages(tmp_path / "synthetic-unrelated-error.pdf")
    error = DocumentLoadError("synthetic source failure", code="input_changed")

    def changed_page(page):
        raise error

    monkeypatch.setattr(pdf_documents, "find_page_tables", changed_page)
    with pytest.raises(DocumentLoadError) as caught:
        load_file(path)
    assert caught.value is error


def test_keyboard_interrupt_is_not_converted_to_a_table_diagnostic(tmp_path, monkeypatch):
    path = _three_pages(tmp_path / "synthetic-interruption.pdf")

    def interrupted_page(page):
        raise KeyboardInterrupt

    monkeypatch.setattr(pdf_documents, "find_page_tables", interrupted_page)
    with pytest.raises(KeyboardInterrupt):
        load_file(path)


def test_page_count_mismatch_still_fails_before_table_detection(tmp_path, monkeypatch):
    path = _three_pages(tmp_path / "synthetic-page-mismatch.pdf")
    original_open = pdfplumber.open

    def missing_page(*args, **kwargs):
        document = original_open(*args, **kwargs)
        document._pages = document.pages[:2]
        return document

    monkeypatch.setattr(pdfplumber, "open", missing_page)
    with (
        patch.object(pdf_documents, "find_page_tables") as find_tables,
        pytest.raises(DocumentLoadError) as caught,
    ):
        load_file(path)
    assert caught.value.code == "pdf_structure_error"
    find_tables.assert_not_called()


def test_plain_text_reader_failure_is_not_swallowed(tmp_path, monkeypatch):
    path = _three_pages(tmp_path / "synthetic-plain-text-failure.pdf")

    def unreadable_page(*args, **kwargs):
        raise RuntimeError("synthetic unreadable content")

    monkeypatch.setattr(PageObject, "extract_text", unreadable_page)
    with pytest.raises(DocumentLoadError) as caught:
        load_file(path)
    assert caught.value.code == "parse_error"
