"""M2 closeout regressions use only authored fixtures and synthetic encoders."""

import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_corpus import fixture_records, publish, register
from test_import_pipeline import ImportEmbedding, enqueue
from test_import_pipeline import context as import_context
from test_persistent_index import FakeFactory

from kb_agent.config import LocalSettings
from kb_agent.ingestion.folder_scan import scan_folder
from kb_agent.management.maintenance import rebuild
from kb_agent.observability.support import diagnostics
from kb_agent.retrieval.persistent import IndexStore
from kb_agent.storage.catalog import Catalog
from kb_agent.storage.database import StorageError
from kb_agent.storage.maintenance import delete_document, duplicate_candidates, metadata


@pytest.fixture
def context(tmp_path):
    yield from import_context.__wrapped__(tmp_path)


def populate(data_dir, root):
    with Catalog(data_dir, initialize=True) as catalog:
        doc = register(catalog, root)
        publish(catalog, doc)
        return doc.doc_id, catalog.snapshot().corpus_id


def test_actual_import_rename_preserves_ids_but_existing_copy_does_not_merge(context):
    catalog, runner, source = context
    first = enqueue(context)
    assert runner.run(first)["state"] == "succeeded"
    doc = catalog.snapshot().records()[0]["doc_id"]
    chunks = [r["id"] for r in catalog.snapshot().chunks()]
    (source / "synthetic.txt").rename(source / "renamed.txt")
    second = runner.jobs.create(source, ["renamed.txt"], runner.spec)
    assert runner.run(second)["state"] == "succeeded"
    assert catalog.summary()["documents"] == 1
    assert catalog.document(doc).relative_path == "renamed.txt"
    assert [r["id"] for r in catalog.snapshot().chunks()] == chunks
    (source / "copy.txt").write_bytes((source / "renamed.txt").read_bytes())
    third = runner.jobs.create(source, ["copy.txt"], runner.spec)
    assert runner.run(third)["state"] == "succeeded"
    assert catalog.summary()["documents"] == 2


def test_delete_blocks_publish_retry_and_preview_and_clears_indexes(context):
    catalog, runner, source = context
    first = enqueue(context)
    runner.run(first)
    doc = catalog.snapshot().records()[0]["doc_id"]
    delete_document(catalog, doc, runner.settings.data_dir)
    assert not catalog.snapshot().records()
    assert catalog.summary()["positions"] == catalog.summary()["chunks"] == 0
    assert not (runner.settings.data_dir / "storage/indexes").exists()
    assert (source / "synthetic.txt").exists()
    rows, chunks = fixture_records()
    with pytest.raises(StorageError, match="DOCUMENT_DELETED"):
        catalog.publish_content(doc, expected_revision=1, records=rows, chunks=chunks)
    with pytest.raises(StorageError, match="DOCUMENT_DELETED"):
        runner.jobs.create(source, ["synthetic.txt"], runner.spec)
    preview = scan_folder(
        source, settings=runner.settings, catalog=catalog, recursive=True, exclude_patterns=[]
    )
    assert preview["files"] == []


def test_metadata_and_duplicate_hints_do_not_merge_or_read_deleted_text(context):
    catalog, runner, _ = context
    runner.run(enqueue(context, ("a.txt", "b.txt")))
    docs = catalog.corpus_descriptor()["documents"]
    values = dict(
        report_type="研究", project_stage="设计", document_date="2026-10-04", business_version="v2"
    )
    before = catalog.snapshot().corpus_id
    assert metadata(catalog, docs[0]["doc_id"], values) == dict(values, project_name="")
    assert catalog.snapshot().corpus_id == before
    assert len(duplicate_candidates(catalog, runner.settings)["pairs"]) == 1
    delete_document(catalog, docs[0]["doc_id"], runner.settings.data_dir)
    assert duplicate_candidates(catalog, runner.settings)["pairs"] == []
    with pytest.raises(StorageError, match="METADATA_INVALID"):
        metadata(catalog, docs[1]["doc_id"], dict(values, document_date="2026-02-31"))


def test_migration_rechunks_and_failure_rolls_back(context):
    catalog, runner, _ = context
    runner.run(enqueue(context))
    old = catalog.snapshot().corpus_id
    embedder = ImportEmbedding()
    embedder.fingerprint["revision"] = "2"
    embedder.rehash()

    class Broken:
        def build(self, *a, **k):
            raise StorageError("INDEX_BUILD_FAILED")

    with pytest.raises(StorageError, match="INDEX_BUILD_FAILED"):
        rebuild(catalog, runner.settings, migrate=True, embedder=embedder, indexes=Broken())
    assert catalog.snapshot().corpus_id == old
    result = rebuild(
        catalog,
        runner.settings,
        migrate=True,
        embedder=embedder,
        indexes=IndexStore(runner.settings.data_dir, client_factory=FakeFactory()),
    )
    assert result["index_ready"] and embedder.chunk_calls == 2
    assert all(
        r["embedding_version"] == embedder.fingerprint["sha256"]
        for r in catalog.snapshot().records()
    )


def test_migration_after_an_interrupted_one_reuses_the_cached_vectors(context):
    """#77: each batch reaches the vector cache before the build ends, so a stopped
    migrate leaves its model work behind; the next migrate must not encode it again."""
    catalog, runner, _ = context
    runner.run(enqueue(context, ("a.txt", "b.txt")))
    before = catalog.snapshot().corpus_id
    phases = []

    def interrupted(phase, *rest):
        phases.append(phase)

    def check():
        if phases and phases[-1] == "validating":
            raise StorageError("MAINTENANCE_CANCELLED")

    first = ImportEmbedding()
    first.fingerprint["chunking"] = "synthetic-v2"
    first.rehash()
    indexes = IndexStore(runner.settings.data_dir, client_factory=FakeFactory())
    indexes.progress = interrupted
    with pytest.raises(StorageError, match="MAINTENANCE_CANCELLED"):
        rebuild(
            catalog, runner.settings, migrate=True, embedder=first, indexes=indexes, check=check
        )
    assert first.document_calls > 0 and catalog.snapshot().corpus_id == before
    again = ImportEmbedding()
    again.fingerprint = dict(first.fingerprint)
    result = rebuild(
        catalog,
        runner.settings,
        migrate=True,
        embedder=again,
        indexes=IndexStore(runner.settings.data_dir, client_factory=FakeFactory()),
    )
    assert result["index_ready"] and again.document_calls == 0
    assert all(r["chunker_version"] == "synthetic-v2" for r in catalog.snapshot().records())


def test_cancelled_migration_rejects_late_chunks_and_rolls_back(context, monkeypatch):
    catalog, runner, _ = context
    runner.run(enqueue(context))
    before = catalog.snapshot().corpus_id
    doc_id = catalog.snapshot().records()[0]["doc_id"]
    revisions = catalog.versions(doc_id)
    cancelled = False
    chunk = runner.embedder.chunk_records

    def late_chunks(records):
        nonlocal cancelled
        result = chunk(records)
        cancelled = True
        return result

    def check():
        if cancelled:
            raise StorageError("MAINTENANCE_CANCELLED")

    monkeypatch.setattr(runner.embedder, "chunk_records", late_chunks)
    with pytest.raises(StorageError, match="MAINTENANCE_CANCELLED"):
        rebuild(
            catalog,
            runner.settings,
            migrate=True,
            embedder=runner.embedder,
            indexes=runner.indexes,
            check=check,
        )
    assert catalog.snapshot().corpus_id == before
    assert catalog.versions(doc_id) == revisions


def test_migration_cancelled_after_index_returns_rolls_back_metadata(context):
    catalog, runner, _ = context
    runner.run(enqueue(context))
    before = catalog.snapshot().corpus_id
    doc_id = catalog.snapshot().records()[0]["doc_id"]
    revisions = catalog.versions(doc_id)
    cancelled = False
    embedder = ImportEmbedding()
    embedder.fingerprint["revision"] = "2"
    embedder.rehash()

    class ReturningIndex:
        @contextmanager
        def build(self, *args, **kwargs):
            nonlocal cancelled
            assert len(catalog.versions(doc_id)) == len(revisions) + 1
            yield
            cancelled = True

    def check():
        if cancelled:
            raise StorageError("MAINTENANCE_CANCELLED")

    with pytest.raises(StorageError, match="MAINTENANCE_CANCELLED"):
        rebuild(
            catalog,
            runner.settings,
            migrate=True,
            embedder=embedder,
            indexes=ReturningIndex(),
            check=check,
        )
    assert catalog.snapshot().corpus_id == before
    assert catalog.versions(doc_id) == revisions


def test_cancelled_rebuild_rejects_late_embeddings_before_publication(context, monkeypatch):
    catalog, runner, _ = context
    runner.run(enqueue(context))
    indexes = IndexStore(runner.settings.data_dir, client_factory=runner.indexes._client_factory)
    references = indexes.root / "refs"
    before = {path.name: path.read_bytes() for path in references.iterdir()}
    cancelled = False
    encode = runner.embedder.encode_documents
    progress = indexes.progress

    def late_embeddings(texts):
        nonlocal cancelled
        result = encode(texts)
        cancelled = True
        return result

    def check():
        if cancelled:
            raise StorageError("MAINTENANCE_CANCELLED")

    monkeypatch.setattr(runner.embedder, "encode_documents", late_embeddings)
    with pytest.raises(StorageError, match="MAINTENANCE_CANCELLED"):
        rebuild(
            catalog,
            runner.settings,
            embedder=runner.embedder,
            indexes=indexes,
            check=check,
        )
    assert {path.name: path.read_bytes() for path in references.iterdir()} == before
    assert indexes.progress is progress
    with indexes.open(catalog.snapshot(), runner.embedder) as index:
        assert index.search("库存", 1)


def test_cancellation_after_delete_keeps_committed_tombstone(context, monkeypatch):
    from kb_agent.management import maintenance

    catalog, runner, _ = context
    runner.run(enqueue(context))
    doc_id = catalog.snapshot().records()[0]["doc_id"]
    cancelled = False
    remove = maintenance.delete_documents

    def deleted(*args, **kwargs):
        nonlocal cancelled
        remove(*args, **kwargs)
        cancelled = True

    def check():
        if cancelled:
            raise StorageError("MAINTENANCE_CANCELLED")

    monkeypatch.setattr(maintenance, "create_embedding", lambda settings: runner.embedder)
    monkeypatch.setattr(maintenance, "delete_documents", deleted)
    with pytest.raises(StorageError, match="MAINTENANCE_CANCELLED"):
        maintenance.execute(catalog, runner.settings, "delete", {"doc_id": doc_id}, check=check)
    assert catalog.document(doc_id).deleted
    assert not catalog.snapshot().records()


def test_cancelled_maintenance_records_durable_failure(tmp_path):
    from kb_agent.management.maintenance import run
    from kb_agent.storage.maintenance import create_job, job_state

    settings = LocalSettings(data_dir=tmp_path / "home")
    with Catalog(settings.data_dir, initialize=True) as catalog:
        identifier = create_job(catalog, "duplicates", {})

    def check():
        raise StorageError("MAINTENANCE_CANCELLED")

    run(settings, identifier, check=check)
    with Catalog(settings.data_dir) as catalog:
        result = job_state(catalog, identifier)
    assert result["state"] == "failed" and result["error_code"] == "MAINTENANCE_CANCELLED"


def legacy_feedback(catalog, run_id, rating, note):
    catalog._connection.execute(
        "INSERT INTO feedback VALUES (?,?,?,?,?)",
        ("f" * 32, run_id, rating, note, 1),
    )


def test_diagnostics_exclude_legacy_feedback_content(tmp_path):
    data = tmp_path / "PRIVATE_PATH_SENTINEL"
    populate(data, tmp_path)
    settings = LocalSettings(data_dir=data, model_alias="PRIVATE_ALIAS_SENTINEL")
    with Catalog(data) as catalog:
        legacy_feedback(catalog, "a" * 32, "down", "PRIVATE_NOTE_SENTINEL")
        value = diagnostics(catalog, settings, probe=lambda p, **kw: {"memory_bytes": 32 * 1024**3})
        assert "PRIVATE" not in json.dumps(value)


def test_ordinary_maintenance_publishes_durable_result(tmp_path):
    from kb_agent.management.library import LibraryService

    settings = LocalSettings(data_dir=tmp_path / "home")
    populate(settings.data_dir, tmp_path)
    library = LibraryService(settings)
    library.initialize()
    try:
        job = library.maintenance("duplicates", {})["job_id"]
        deadline = time.monotonic() + 20
        while library.busy:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        result = library.maintenance_state()["jobs"][0]
        assert result["job_id"] == job and result["state"] == "succeeded", result
        assert not (settings.data_dir / "storage/library-staging").exists()
    finally:
        library.close()


def test_diagnostics_do_not_probe_a_managed_gpu_runtime(tmp_path, monkeypatch):
    import subprocess

    from kb_agent import __version__
    from kb_agent.observability import support

    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("GPU process"))
    hardware = support.hardware(tmp_path)
    assert "gpu_memory_mib" not in hardware and "windows_x64" not in hardware
    settings = LocalSettings(data_dir=tmp_path / "data")
    observed = []

    def probe(path):
        observed.append(path)
        return hardware

    with Catalog(settings.data_dir, initialize=True) as catalog:
        value = support.diagnostics(catalog, settings, probe=probe)
    assert observed == [settings.data_dir]
    assert "runtime_profile" not in value["configuration"]
    assert value["version"] == __version__ and value["development_milestone"] == "M3"
    assert "runtime_dir" not in value["configuration"]


def test_initialization_leaves_retired_backup_work_untouched(tmp_path):
    from kb_agent.management.library import LibraryService

    data = tmp_path / "home"
    sentinels = [
        data / "storage/backup-work/unrecognized/sentinel",
        data / "storage/restore-work/unrecognized/sentinel",
        data / "storage/restore-journal.json",
        data / "backups" / ("a" * 32 + ".tmp"),
        data / ".restore/sentinel",
        data / ".check-12345678/sentinel",
    ]
    for path in sentinels:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"frozen synthetic backup")
    staging = data / "storage/import-staging/parse-abandoned"
    staging.mkdir(parents=True)
    (staging / "sentinel").write_bytes(b"abandoned synthetic parse")
    library = LibraryService(LocalSettings(data_dir=data))
    try:
        library.initialize()
        assert library.state()["available"]
        assert not staging.exists()
        assert all(path.read_bytes() == b"frozen synthetic backup" for path in sentinels)
    finally:
        library.close()


def test_service_restart_resumes_conversation_deletions_and_blocks_failed_cleanup(
    tmp_path, monkeypatch
):
    from kb_agent.management.library import LibraryService
    from kb_agent.storage.conversations import ConversationStore
    from kb_agent.storage.qa_runs import RunStore

    settings = LocalSettings(data_dir=tmp_path / "home")
    with Catalog(settings.data_dir, initialize=True):
        pass
    rid = "e" * 32
    runs = RunStore(settings.data_dir / "app-runs")
    runs.save(dict(request_id=rid, question="synthetic", state="completed"))
    with ConversationStore(settings.data_dir) as store:
        conversation = store.create("synthetic")
        assert store.append(conversation["conversation_id"], generation=0, revision=0, run_id=rid)
        assert store.delete(conversation["conversation_id"], 0) == [rid]
    library = LibraryService(settings)
    with monkeypatch.context() as patch:
        patch.setattr(RunStore, "remove_record", lambda *a: (_ for _ in ()).throw(OSError()))
        try:
            library.initialize()
            assert not library.state()["available"]
            assert library.state()["error_code"] == "RUN_DELETE_FAILED"
            assert runs.is_deleted(rid) and runs._path(rid).exists()
        finally:
            library.close()
    reopened = LibraryService(settings)
    try:
        reopened.initialize()
        assert reopened.state()["available"]
        assert runs.is_deleted(rid) and not runs._path(rid).exists()
        with ConversationStore(settings.data_dir) as store:
            assert store.delete(conversation["conversation_id"], 0) == []
    finally:
        reopened.close()


@pytest.mark.parametrize("failure", ["operation", "cleanup"])
def test_maintenance_failure_uses_maintenance_or_cleanup_code(tmp_path, monkeypatch, failure):
    from kb_agent.management.library import LibraryError, LibraryService

    settings = LocalSettings(data_dir=tmp_path / "home")
    library = LibraryService(settings)
    library.initialize()

    class Retrieval:
        starts = 0

        def pause(self):
            pass

        def start(self):
            self.starts += 1

        def close(self):
            pass

    retrieval = Retrieval()
    library._retrieval = retrieval
    if failure == "cleanup":
        library._run_operation = lambda *args, **kwargs: None

        def cleanup(*args):
            raise StorageError("LIBRARY_CLEANUP_FAILED")

        monkeypatch.setattr("kb_agent.storage.maintenance.clean_staging", cleanup)
    else:

        def operation(*args, **kwargs):
            raise LibraryError("MAINTENANCE_FAILED")

        library._run_operation = operation
    try:
        identifier = library.maintenance("duplicates", {})["job_id"]
        deadline = time.monotonic() + 10
        while library.busy:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        if failure == "cleanup":
            assert library._error == "LIBRARY_CLEANUP_FAILED"
            assert not library.state()["available"]
            assert retrieval.starts == 0
        else:
            result = next(
                row for row in library.maintenance_state()["jobs"] if row["job_id"] == identifier
            )
            assert result["state"] == "failed" and result["error_code"] == "MAINTENANCE_FAILED"
            assert library.state()["available"] and retrieval.starts == 1
    finally:
        library.close()
