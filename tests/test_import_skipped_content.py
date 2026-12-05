"""Self-authored files: content a successful parse skipped reaches the import result (#60)."""

import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest
from pdf_table_fixtures import financial_table, write_pdf
from pptx import Presentation
from pptx.util import Inches
from test_corpus import publish, register
from test_import_pipeline import ImportEmbedding
from test_persistent_index import FakeFactory
from test_pptx_documents import blank_slide, category_chart, save

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.config import LocalSettings
from kb_agent.ingestion import pdf_documents
from kb_agent.ingestion.import_pipeline import ImportRunner
from kb_agent.ingestion.parse_source import SKIPPED_CONTENT, parse_source
from kb_agent.management.maintenance import rebuild
from kb_agent.retrieval.persistent import IndexStore
from kb_agent.storage import database
from kb_agent.storage.catalog import Catalog
from kb_agent.storage.maintenance import delete_documents

NONE = dict.fromkeys(SKIPPED_CONTENT, 0)
PDF_SKIPS = {**NONE, "pdf_table_pages_skipped": 1, "pdf_table_pages_skipped_parser_error": 1}
DECK_SKIPS = {**NONE, "pptx_invalid_graphics": 1}


def failing_middle_page(path, monkeypatch):
    """Three table pages; table detection on page 2 raises, its text still parses."""
    write_pdf(path, [financial_table(title=f"自编第 {page} 页利润表") for page in (1, 2, 3)])
    original = pdf_documents.find_page_tables

    def faulty(page):
        if page.page_number == 2:
            raise RuntimeError("synthetic unsafe marker")
        return original(page)

    monkeypatch.setattr(pdf_documents, "find_page_tables", faulty)
    return path


def invalid_chart_deck(directory):
    presentation = Presentation()
    slide = blank_slide(presentation)
    slide.shapes.add_textbox(0, 0, Inches(3), Inches(1)).text = "自编业绩说明"
    shape = category_chart(slide.shapes)
    reference = shape.element.xpath(".//c:chart")[0]
    reference.getparent().remove(reference)
    return save(presentation, directory, "synthetic-deck.pptx")


@pytest.fixture
def context(tmp_path):
    source = tmp_path / "self-authored"
    source.mkdir()
    settings = LocalSettings(data_dir=tmp_path / "home")
    with Catalog(settings.data_dir, initialize=True) as catalog:
        runner = ImportRunner(
            catalog,
            settings,
            ImportEmbedding(),
            indexes=IndexStore(settings.data_dir, client_factory=FakeFactory()),
        )
        yield catalog, runner, source


def test_parse_reports_whitelisted_counts_only_and_none_when_nothing_was_parsed(
    tmp_path, monkeypatch
):
    settings = LocalSettings(data_dir=tmp_path / "home")
    pdf = failing_middle_page(tmp_path / "synthetic-tables.pdf", monkeypatch)
    parsed = parse_source(pdf, settings=settings, reuse_digest=None)
    assert parsed["skipped"] == PDF_SKIPS
    assert "synthetic unsafe marker" not in json.dumps(parsed, ensure_ascii=False)
    # Reuse and verification parse nothing, so they claim nothing either way.
    reused = parse_source(pdf, settings=settings, reuse_digest=parsed["digest"])
    assert reused["records"] is None and reused["skipped"] is None
    deck = parse_source(invalid_chart_deck(tmp_path), settings=settings, reuse_digest=None)
    assert deck["skipped"] == DECK_SKIPS
    text = tmp_path / "synthetic.txt"
    text.write_text("自编正文。", encoding="utf-8")
    assert parse_source(text, settings=settings, reuse_digest=None)["skipped"] == NONE


def test_counts_stay_with_the_version_through_reuse_and_are_replaced_on_retry(context, monkeypatch):
    catalog, runner, source = context
    failing_middle_page(source / "synthetic-tables.pdf", monkeypatch)
    invalid_chart_deck(source)
    (source / "synthetic.txt").write_text("自编正文。", encoding="utf-8")
    names = ["synthetic-tables.pdf", "synthetic-deck.pptx", "synthetic.txt"]
    chunk_records = runner.embedder.chunk_records
    calls = []

    def first_pdf_fails(records):
        calls.append(len(records))
        if len(calls) == 1:  # the PDF is the first file, after its version is reserved
            raise RuntimeError("synthetic interruption")
        return chunk_records(records)

    monkeypatch.setattr(runner.embedder, "chunk_records", first_pdf_fails)
    job = runner.jobs.create(source, names, runner.spec)
    interrupted = runner.run(job)
    assert interrupted["state"] == "retryable_failed"
    assert [item["skipped"] for item in interrupted["items"]] == [
        None,
        DECK_SKIPS,
        NONE,
    ]
    assert interrupted["partial"] == 1
    retried = runner.run(job)
    assert retried["state"] == "succeeded"
    expected = [PDF_SKIPS, DECK_SKIPS, NONE]
    assert [item["skipped"] for item in retried["items"]] == expected
    assert retried["partial"] == 2
    # Unchanged files are reused without parsing; the stored counts still show, once.
    parsed = len(calls)
    again = runner.run(runner.jobs.create(source, names, runner.spec))
    assert len(calls) == parsed
    assert [item["skipped"] for item in again["items"]] == expected
    assert again["partial"] == 2
    rows = catalog._connection.execute("SELECT count(*) FROM version_skips").fetchone()[0]
    assert rows == 3
    pdf_doc = runner.jobs.items(job)[0]["doc_id"]
    delete_documents(catalog, [pdf_doc], runner.settings.data_dir)
    left = catalog._connection.execute(
        "SELECT count(*) FROM version_skips WHERE doc_id=?", (pdf_doc,)
    ).fetchone()[0]
    assert left == 0


def test_rechunking_for_a_new_retrieval_setup_keeps_the_counts(context, monkeypatch):
    catalog, runner, source = context
    failing_middle_page(source / "synthetic-tables.pdf", monkeypatch)
    job = runner.jobs.create(source, ["synthetic-tables.pdf"], runner.spec)
    assert runner.run(job)["items"][0]["skipped"] == PDF_SKIPS
    doc_id = runner.jobs.items(job)[0]["doc_id"]
    embedder = ImportEmbedding()
    embedder.fingerprint["revision"] = "2"
    embedder.rehash()
    indexes = IndexStore(runner.settings.data_dir, client_factory=FakeFactory())
    rebuild(catalog, runner.settings, migrate=True, embedder=embedder, indexes=indexes)
    assert catalog.document(doc_id).current_revision == 2
    stored = catalog._connection.execute(
        "SELECT revision, counts_json FROM version_skips WHERE doc_id=? ORDER BY revision",
        (doc_id,),
    ).fetchall()
    assert [row[0] for row in stored] == [1, 2]
    assert json.loads(stored[1][1]) == PDF_SKIPS


def test_upgrade_keeps_corpus_identity_and_leaves_older_versions_unknown(tmp_path, monkeypatch):
    home = tmp_path / "self-authored-home"
    with monkeypatch.context() as patch:
        patch.setattr(database, "MIGRATIONS", database.MIGRATIONS[:8])
        with Catalog(home, initialize=True) as catalog:
            publish(catalog, register(catalog, tmp_path))
            before = catalog.snapshot().corpus_id
    with pytest.raises(database.StorageError, match="STORAGE_MIGRATION_REQUIRED"):
        Catalog(home)
    with Catalog(home, initialize=True) as catalog:
        assert catalog.summary()["schema_version"] == 9
        assert catalog.snapshot().corpus_id == before
        assert catalog._connection.execute("SELECT count(*) FROM version_skips").fetchone()[0] == 0
    backups = list((home / "storage" / "backups").glob("metadata-v8-*.sqlite3"))
    assert len(backups) == 1
    with closing(sqlite3.connect(backups[0])) as connection:
        assert connection.execute("SELECT max(version) FROM schema_version").fetchone()[0] == 8
