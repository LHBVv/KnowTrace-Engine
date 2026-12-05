"""Persistent parsed content with synthetic records and model-free retrieval."""

import json
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from threading import Event

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.retrieval.interfaces import RetrievalError, SearchHit
from kb_agent.retrieval.service import RetrievalService
from kb_agent.storage import database
from kb_agent.storage.catalog import Catalog
from kb_agent.storage.database import StorageError
from kb_agent.storage.memory import MemoryRepository

VERSIONS = dict(
    parser_version="synthetic-v1", chunker_version="synthetic-v1", embedding_version="synthetic-v1"
)


class HistoricalCatalog(Catalog):
    """Frozen pre-v6 document reader used only to construct old-schema fixtures."""

    def document(self, doc_id):
        from kb_agent.domain.catalog import Document

        row = self._connection.execute(
            "SELECT doc_id,source_id,relative_path,authorization,processing_state,current_revision,error_code FROM documents WHERE doc_id=?",
            (doc_id,),
        ).fetchone()
        return Document(**dict(row))


def fixture_records(text="自编制度：报销必须先由部门负责人审核。", **metadata):
    rows = [
        dict(
            source_id="legacy-path-hash",
            source="parser-name",
            source_path="never-open-this",
            location="第1页",
            text=text,
            page=1,
            **metadata,
        )
    ]
    return rows, chunks_for(rows)


def chunks_for(rows):
    return [
        dict(
            id=f"parser-chunk-{i}",
            text=row["text"],
            metadata={
                **{k: deepcopy(v) for k, v in row.items() if k not in {"text", "context_prefix"}},
                "chunk": 1,
            },
        )
        for i, row in enumerate(rows)
    ]


def register(catalog, tmp_path, path="synthetic.txt", digest="a" * 64):
    source = catalog.register_source(tmp_path / "source-not-created")
    doc = catalog.register_document(source.source_id, path)
    return catalog.record_version(doc.doc_id, digest, **VERSIONS)


def publish(catalog, doc, rows=None, chunks=None):
    if rows is None:
        rows, chunks = fixture_records()
    return catalog.publish_content(
        doc.doc_id, expected_revision=doc.current_revision, records=rows, chunks=chunks
    )


@pytest.fixture
def catalog(tmp_path):
    with Catalog(tmp_path / "data", initialize=True) as result:
        yield result


def test_persisted_content_reopens_and_is_readable_in_another_process(tmp_path):
    data_dir = tmp_path / "data"
    with Catalog(data_dir, initialize=True) as store:
        doc = register(store, tmp_path)
        publish(store, doc)
        snapshot = store.snapshot()
        assert not store._connection.in_transaction
    with Catalog(data_dir) as reopened:
        again = reopened.snapshot()
        assert again.corpus_id == snapshot.corpus_id
        assert again.records() == snapshot.records() and again.chunks() == snapshot.chunks()
    src = str(Path(__file__).resolve().parents[1] / "src")
    probe = """import json, sys
sys.path.insert(0, sys.argv[1])
from kb_agent.storage.catalog import Catalog
with Catalog(sys.argv[2]) as catalog:
    snapshot = catalog.snapshot()
    print(json.dumps(dict(corpus_id=snapshot.corpus_id, chunks=len(snapshot.chunks()))))
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", probe, src, str(data_dir)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == dict(corpus_id=snapshot.corpus_id, chunks=1)


def test_same_directory_documents_share_page_labels_without_collisions(catalog, tmp_path):
    first, second = register(catalog, tmp_path), register(catalog, tmp_path, "second.txt")
    publish(catalog, first)
    publish(catalog, second)
    snapshot = catalog.snapshot()
    assert {row["source_id"] for row in snapshot.records()} == {first.doc_id, second.doc_id}
    assert len({row["position_id"] for row in snapshot.records()}) == 2
    assert len({chunk["id"] for chunk in snapshot.chunks()}) == 2
    assert snapshot.get_record(first.doc_id, "第1页")["doc_id"] == first.doc_id


def test_canonical_provenance_and_stable_ids_survive_rename(catalog, tmp_path):
    doc = register(catalog, tmp_path)
    publish(catalog, doc)
    old = catalog.snapshot()
    assert old.records()[0]["source"] == "synthetic.txt"
    assert "never-open" not in old.records()[0]["source_path"]
    catalog.rename_document(doc.doc_id, "renamed/report.txt")
    catalog.relocate_source(doc.source_id, tmp_path / "moved-source")
    new = catalog.snapshot()
    assert old.chunks()[0]["id"] == new.chunks()[0]["id"]
    assert old.records()[0]["position_id"] == new.records()[0]["position_id"]
    assert new.records()[0]["source"] == "renamed/report.txt"
    assert old.records()[0]["source"] == "synthetic.txt"
    assert old.corpus_id != new.corpus_id


def test_input_and_returned_nested_metadata_are_detached(catalog, tmp_path):
    doc = register(catalog, tmp_path)
    rows, pieces = fixture_records(extra={"synthetic": ["original"]})
    publish(catalog, doc, rows, pieces)
    rows[0]["extra"]["synthetic"].append("mutation")
    pieces[0]["text"] = "mutation"
    snapshot = catalog.snapshot()
    records = snapshot.records()
    records[0]["extra"].clear()
    chunk = snapshot.get_chunk(snapshot.chunks()[0]["id"])
    chunk["metadata"]["extra"].clear()
    assert snapshot.get_record(doc.doc_id, "第1页")["extra"] == {"synthetic": ["original"]}
    assert snapshot.chunks()[0]["metadata"]["extra"] == {"synthetic": ["original"]}


def test_repeated_headers_and_original_cell_positions_survive(catalog, tmp_path):
    doc = register(catalog, tmp_path, "synthetic.xlsx")
    row = dict(
        source_id="parsed",
        source="ignored",
        location="'表一'!A3:B3",
        text="表头\n前半行；后半行",
        context_prefix="表头\n",
        worksheet="表一",
        cell_range="A3:B3",
        row=3,
    )
    pieces = chunks_for([row])
    pieces[0]["text"] = "表头\n后半行"
    publish(catalog, doc, [row], pieces)
    snapshot = catalog.snapshot()
    assert snapshot.records()[0]["context_prefix"] == "表头\n"
    assert snapshot.chunks()[0]["text"] == "表头\n后半行"
    assert snapshot.chunks()[0]["metadata"]["cell_range"] == "A3:B3"
    reference = MemoryRepository(snapshot.records(), snapshot.chunks())
    assert reference.records() == snapshot.records()


def test_publishing_is_idempotent_but_sealed_content_cannot_change(catalog, tmp_path):
    doc = register(catalog, tmp_path)
    digest = publish(catalog, doc)
    rows, chunks = fixture_records()
    chunks[0]["id"] = "different-transient-parser-id"
    rows[0]["source_path"] = "another-transient-parser-path"
    chunks[0]["metadata"]["source_path"] = rows[0]["source_path"]
    assert publish(catalog, doc, rows, chunks) == digest
    assert catalog.summary()["chunks"] == 1
    different_rows, different_chunks = fixture_records("另一份自编正文。")
    with pytest.raises(StorageError, match="DOCUMENT_CONTENT_CONFLICT"):
        publish(catalog, doc, different_rows, different_chunks)
    assert catalog.snapshot().records()[0]["text"] == rows[0]["text"]


def test_old_snapshot_survives_updates_and_new_ids_never_reuse_old_version(catalog, tmp_path):
    doc = register(catalog, tmp_path)
    publish(catalog, doc)
    old = catalog.snapshot()
    newer = catalog.record_version(doc.doc_id, "b" * 64, **VERSIONS)
    assert catalog.snapshot().records() == []  # Never silently fall back to old content.
    with pytest.raises(StorageError, match="DOCUMENT_VERSION_CONFLICT"):
        publish(catalog, doc)
    rows, chunks = fixture_records("新自编制度：审核后交财务。")
    publish(catalog, newer, rows, chunks)
    current = catalog.snapshot()
    assert current.records()[0]["document_revision"] == 2
    assert current.chunks()[0]["id"] != old.chunks()[0]["id"]
    assert old.get_record(doc.doc_id, "第1页")["document_revision"] == 1
    assert old.chunks()[0]["text"] != current.chunks()[0]["text"]
    assert catalog.summary()["chunks"] == 2  # History is retained, not overwritten.


@pytest.mark.parametrize("state", ["pending", "denied"])
def test_legacy_authorization_neither_filters_nor_changes_corpus_identity(catalog, tmp_path, state):
    doc = register(catalog, tmp_path)
    publish(catalog, doc)
    old = catalog.snapshot()
    catalog._connection.execute(
        "UPDATE documents SET authorization=? WHERE doc_id=?", (state, doc.doc_id)
    )
    publish(catalog, doc)
    assert catalog.snapshot().corpus_id == old.corpus_id
    assert catalog.snapshot().records() == old.records()


def test_deleted_records_leave_current_snapshot_but_not_frozen_snapshot(catalog, tmp_path):
    doc = register(catalog, tmp_path)
    publish(catalog, doc)
    old = catalog.snapshot()
    catalog._connection.execute("UPDATE documents SET deleted=1 WHERE doc_id=?", (doc.doc_id,))
    assert catalog.snapshot().records() == [] and old.records()
    with pytest.raises(StorageError, match="DOCUMENT_DELETED"):
        publish(catalog, doc)


def test_success_flag_without_publication_never_exposes_content(catalog, tmp_path):
    doc = register(catalog, tmp_path)
    catalog.set_processing_state(doc.doc_id, "succeeded", expected_revision=1)
    assert catalog.snapshot().records() == []
    publish(catalog, doc)
    catalog.set_processing_state(
        doc.doc_id, "retryable_failed", expected_revision=1, error_code="synthetic_failure"
    )
    assert catalog.snapshot().records() == []


@pytest.mark.parametrize(
    "damage",
    [
        "empty",
        "missing_chunk",
        "duplicate_position",
        "mixed_docs",
        "wrong_metadata",
        "wrong_text",
        "web",
    ],
)
def test_invalid_content_never_leaves_partial_rows(catalog, tmp_path, damage):
    doc = register(catalog, tmp_path)
    rows, chunks = fixture_records()
    if damage == "empty":
        rows, chunks = [], []
    elif damage == "missing_chunk":
        chunks = []
    elif damage == "duplicate_position":
        rows *= 2
    elif damage == "mixed_docs":
        rows.append({**rows[0], "source_id": "another-doc"})
        chunks = chunks_for(rows)
    elif damage == "wrong_metadata":
        chunks[0]["metadata"]["page"] = 999
    elif damage == "wrong_text":
        chunks[0]["text"] = "fabricated"
    elif damage == "web":
        rows[0].update(
            source_type="web", url="https://example.invalid", fetched_at="2026-10-02T00:00:00Z"
        )
        chunks = chunks_for(rows)
    with pytest.raises(StorageError, match="DOCUMENT_CONTENT_INVALID"):
        publish(catalog, doc, rows, chunks)
    assert catalog.summary()["positions"] == catalog.summary()["chunks"] == 0
    assert catalog.document(doc.doc_id).processing_state == "pending"
    assert catalog._connection.execute("SELECT count(*) FROM version_contents").fetchone()[0] == 0


def test_failure_after_position_insert_rolls_back_complete_publication(catalog, tmp_path):
    doc = register(catalog, tmp_path)
    catalog._connection.execute(
        "CREATE TRIGGER simulated BEFORE INSERT ON chunks BEGIN SELECT RAISE(ABORT, 'private marker'); END"
    )
    with pytest.raises(StorageError, match="STORAGE_CONFLICT"):
        publish(catalog, doc)
    assert catalog.summary()["positions"] == 0
    assert catalog._connection.execute("SELECT count(*) FROM version_contents").fetchone()[0] == 0
    assert catalog.document(doc.doc_id).processing_state == "pending"


def test_interrupt_after_position_insert_rolls_back_and_releases_transaction(catalog, tmp_path):
    doc = register(catalog, tmp_path)
    connection = catalog._connection

    class InterruptBeforeChunks:
        def __getattr__(self, name):
            return getattr(connection, name)

        def executemany(self, sql, values):
            if sql.startswith("INSERT INTO chunks"):
                raise KeyboardInterrupt
            return connection.executemany(sql, values)

    catalog._connection = InterruptBeforeChunks()
    try:
        with pytest.raises(KeyboardInterrupt):
            publish(catalog, doc)
    finally:
        catalog._connection = connection
    assert not connection.in_transaction
    assert catalog.summary()["positions"] == catalog.summary()["chunks"] == 0
    assert connection.execute("SELECT count(*) FROM version_contents").fetchone()[0] == 0
    assert catalog.document(doc.doc_id).processing_state == "pending"


def test_single_read_transaction_does_not_mix_concurrent_publications(catalog, tmp_path):
    doc = register(catalog, tmp_path)
    publish(catalog, doc)
    assert catalog._connection.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
    ready, committed, committed_during_read = Event(), Event(), Event()

    def writer():
        assert ready.wait(5)
        try:
            with Catalog(tmp_path / "data") as other:
                newer = other.record_version(doc.doc_id, "b" * 64, **VERSIONS)
                rows, pieces = fixture_records("并发发布的新自编资料。")
                publish(other, newer, rows, pieces)
        finally:
            committed.set()

    def between_document_and_position_reads(sql):
        if "SELECT * FROM positions" in sql and not ready.is_set():
            ready.set()
            if committed.wait(5):
                committed_during_read.set()

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(writer)
        catalog._connection.set_trace_callback(between_document_and_position_reads)
        try:
            old = catalog.snapshot()
        finally:
            catalog._connection.set_trace_callback(None)
            ready.set()
        pending.result(timeout=5)
    assert committed_during_read.is_set()
    assert old.records()[0]["document_revision"] == 1
    assert old.chunks()[0]["text"] == old.records()[0]["text"]
    assert catalog.snapshot().records()[0]["document_revision"] == 2


def test_snapshot_detects_corrupted_sealed_content(catalog, tmp_path):
    doc = register(catalog, tmp_path)
    publish(catalog, doc)
    catalog._connection.execute("UPDATE chunks SET text = 'synthetic corruption'")
    with pytest.raises(StorageError, match="DOCUMENT_CONTENT_INVALID"):
        catalog.snapshot()
    assert not catalog._connection.in_transaction


def test_measured_token_counts_are_optional_and_validated(catalog, tmp_path):
    doc = register(catalog, tmp_path)
    rows, pieces = fixture_records()
    with pytest.raises(StorageError, match="DOCUMENT_CONTENT_INVALID"):
        catalog.publish_content(
            doc.doc_id,
            expected_revision=1,
            records=rows,
            chunks=pieces,
            token_counts={pieces[0]["id"]: True},
        )
    catalog.publish_content(
        doc.doc_id,
        expected_revision=1,
        records=rows,
        chunks=pieces,
        token_counts={pieces[0]["id"]: 17},
    )
    assert catalog._connection.execute("SELECT token_count FROM chunks").fetchone()[0] == 17


@pytest.mark.parametrize("field", ["token_count", "ordinal"])
def test_sqlite_integer_overflow_is_controlled_before_any_write(catalog, tmp_path, field):
    doc = register(catalog, tmp_path)
    rows, pieces = fixture_records()
    counts = None
    if field == "token_count":
        counts = {pieces[0]["id"]: 1 << 63}
    else:
        pieces[0]["metadata"]["chunk"] = 1 << 63
    with pytest.raises(StorageError, match="DOCUMENT_CONTENT_INVALID"):
        catalog.publish_content(
            doc.doc_id, expected_revision=1, records=rows, chunks=pieces, token_counts=counts
        )
    assert catalog.summary()["positions"] == 0
    assert not catalog._connection.in_transaction


def test_snapshot_never_opens_source_files(catalog, tmp_path, monkeypatch):
    doc = register(catalog, tmp_path)
    rows, chunks = fixture_records()
    monkeypatch.setattr(Path, "open", lambda *a, **k: pytest.fail("source opened"))
    publish(catalog, doc, rows, chunks)
    snapshot = catalog.snapshot()
    assert snapshot.records()
    with pytest.raises(RetrievalError, match="CHUNK_NOT_FOUND"):
        snapshot.get_chunk("unknown")


def test_existing_retrieval_service_resolves_citations_from_persistent_snapshot(catalog, tmp_path):
    doc = register(catalog, tmp_path)
    publish(catalog, doc)
    repository = catalog.snapshot()

    class FixedIndex:
        def search(self, query, top_k):
            return (SearchHit(repository.chunks()[0]["id"], 0.1),)

        def close(self):
            pass

    result = RetrievalService(repository, FixedIndex()).retrieve(
        "报销由谁审核？", 1, strategy="dense"
    )
    assert result.evidence and result.snapshot_id != repository.corpus_id
    evidence = result.evidence[0]
    assert evidence.source.source_id == doc.doc_id and evidence.source.page == 1
    assert evidence.chunk_id == repository.chunks()[0]["id"]
    citation = result.citation(evidence.evidence_id, snapshot_id=result.snapshot_id)
    assert citation.supporting_quote in repository.records()[0]["text"]


def test_index_from_old_revision_cannot_resolve_against_new_snapshot(catalog, tmp_path):
    doc = register(catalog, tmp_path)
    publish(catalog, doc)
    old_id = catalog.snapshot().chunks()[0]["id"]
    newer = catalog.record_version(doc.doc_id, "b" * 64, **VERSIONS)
    publish(catalog, newer)

    class StaleIndex:
        def search(self, query, top_k):
            return (SearchHit(old_id, 0.1),)

    with pytest.raises(RetrievalError, match="CHUNK_NOT_FOUND"):
        RetrievalService(catalog.snapshot(), StaleIndex()).retrieve("审核？", 1, strategy="dense")


def test_actual_schema_one_upgrade_keeps_metadata_and_creates_snapshot_tables(
    tmp_path, monkeypatch
):
    with monkeypatch.context() as old:
        old.setattr(database, "MIGRATIONS", database.MIGRATIONS[:1])
        with HistoricalCatalog(tmp_path, initialize=True) as first:
            doc = register(first, tmp_path)
    with pytest.raises(StorageError, match="STORAGE_MIGRATION_REQUIRED"):
        Catalog(tmp_path)
    with Catalog(tmp_path, initialize=True) as upgraded:
        assert upgraded.document(doc.doc_id) == doc
        assert upgraded.snapshot().records() == []
        publish(upgraded, doc)
        assert len(upgraded.snapshot().records()) == 1
    backups = list((tmp_path / "storage/backups").glob("*.sqlite3"))
    assert len(backups) == 1
    connection = sqlite3.connect(backups[0])
    try:
        assert connection.execute("SELECT max(version) FROM schema_version").fetchone()[0] == 1
        assert connection.execute("SELECT doc_id FROM documents").fetchone()[0] == doc.doc_id
    finally:
        connection.close()
