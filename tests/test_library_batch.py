"""Batch mutations and global list filtering use self-authored records only."""

import sqlite3
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_corpus import publish, register
from test_import_pipeline import context as import_context
from test_import_pipeline import enqueue
from test_maintenance_api import app_context as maintenance_context
from test_persistent_index import FakeFactory

from kb_agent.api.support import BatchMetadataRequest, MaintenanceRequest
from kb_agent.config import LocalSettings
from kb_agent.management import maintenance
from kb_agent.management.library import LibraryService
from kb_agent.retrieval.persistent import IndexStore, VectorCache
from kb_agent.storage.catalog import Catalog
from kb_agent.storage.database import StorageError
from kb_agent.storage.maintenance import delete_documents, metadata, update_metadata_batch


@pytest.fixture
def context(tmp_path):
    yield from import_context.__wrapped__(tmp_path)


@pytest.fixture
def app_context(tmp_path, monkeypatch):
    yield from maintenance_context.__wrapped__(tmp_path, monkeypatch)


def test_remove_exact_import_revision_reuses_published_vectors_on_cache_miss(context, monkeypatch):
    from kb_agent.retrieval.library import LibraryRetriever

    catalog, runner, source = context
    job = enqueue(context, ("target.txt", "kept.txt"))
    assert runner.run(job)["state"] == "succeeded"
    target, kept = (item["doc_id"] for item in runner.jobs.items(job))
    (source / "target.txt").write_text("different fixture version", encoding="utf-8")
    updated = runner.jobs.create(source, ["target.txt"], runner.spec)
    assert runner.run(updated)["state"] == "succeeded"
    monkeypatch.setattr(maintenance, "create_embedding", lambda _: runner.embedder)
    indexes = IndexStore(runner.settings.data_dir, client_factory=runner.indexes._client_factory)
    monkeypatch.setattr(maintenance, "create_index_store", lambda _: indexes)
    calls = runner.embedder.document_calls
    library = LibraryService(runner.settings)
    library.initialize()
    try:
        library.remove_import_revisions(lambda _: ({(target, 1)}, set()))
        assert catalog.document(target).current_revision == 2
        library.remove_import_revisions(lambda _: ({(target, 2)}, {(target, 2)}))
        before = catalog.snapshot()
        assert {row["doc_id"] for row in before.records()} == {target, kept}
        with LibraryRetriever(
            runner.settings.model_copy(update={"rerank_enabled": False}),
            embedder=runner.embedder,
            indexes=runner.indexes,
        ) as reader:
            assert reader.status["state"] == "ready"
            # The vector cache is disposable. Removal must also work if only the sealed
            # current index survives; an embedding service must never be charged.
            with sqlite3.connect(runner.indexes.root / "vector-cache.sqlite3") as cache:
                cache.execute("DELETE FROM vectors")
            library.remove_import_revisions(lambda _: ({(target, 2)}, set()))
            after = catalog.snapshot()
            assert {row["doc_id"] for row in after.records()} == {kept}
            chunk_ids = {item["id"] for item in after.chunks()}
            assert {hit.chunk_id for hit in reader.retrieve("库存").evidence} <= chunk_ids
            with runner.indexes.open(after, runner.embedder) as restored:
                assert {hit.chunk_id for hit in restored.keyword_search("库存")} == chunk_ids
            assert runner.embedder.document_calls == calls
            library.remove_import_revisions(lambda _: ({(kept, 1)}, set()))
            assert reader.initialize()["state"] == "empty"
        (source / "target.txt").write_text("third fixture version", encoding="utf-8")
        later = runner.jobs.create(source, ["target.txt"], runner.spec)
        assert runner.run(later)["state"] == "succeeded"
        assert catalog.document(target).current_revision == 3
        assert {row["text"] for row in catalog.snapshot().records()} == {"third fixture version"}
    finally:
        library.close()


def test_failed_version_index_switch_rolls_back_and_can_retry(context, monkeypatch):
    catalog, runner, _ = context
    job = enqueue(context, ("target.txt", "kept.txt"))
    assert runner.run(job)["state"] == "succeeded"
    target = runner.jobs.items(job)[0]["doc_id"]
    original = catalog.snapshot().corpus_id
    library = LibraryService(runner.settings)
    library.initialize()
    monkeypatch.setattr(maintenance, "create_embedding", lambda _: runner.embedder)
    indexes = IndexStore(runner.settings.data_dir, client_factory=runner.indexes._client_factory)
    monkeypatch.setattr(maintenance, "create_index_store", lambda _: indexes)
    try:
        with monkeypatch.context() as patch:

            def fail(*args, **kwargs):
                raise StorageError("INDEX_BUILD_FAILED")

            patch.setattr(indexes, "build", fail)
            with pytest.raises(StorageError, match="INDEX_BUILD_FAILED"):
                library.remove_import_revisions(lambda _: ({(target, 1)}, set()))
        assert catalog.snapshot().corpus_id == original
        library.remove_import_revisions(lambda _: ({(target, 1)}, set()))
        assert target not in {row["doc_id"] for row in catalog.snapshot().records()}
    finally:
        library.close()


def test_batch_delete_three_marks_all_preserves_files_and_rebuilds_once(context, monkeypatch):
    catalog, runner, source = context
    assert (
        runner.run(enqueue(context, ("one.txt", "two.txt", "three.txt", "keep.txt")))["state"]
        == "succeeded"
    )
    # Import-job status must never replace the requested document status filter.
    library = LibraryService(runner.settings)
    library._initialized = True
    try:
        assert library.state()["total"] == library.state(status="usable")["total"] == 4
        assert library.state(status="attention")["total"] == 0
    finally:
        library.close()
    identifiers = [
        doc["doc_id"]
        for doc in catalog.corpus_descriptor()["documents"]
        if doc["relative_path"] != "keep.txt"
    ]
    calls = []
    original = maintenance.rebuild

    def measured(store, settings, **options):
        calls.append(1)
        indexes = IndexStore(settings.data_dir, client_factory=FakeFactory())
        return original(store, settings, **options | dict(indexes=indexes))

    monkeypatch.setattr(maintenance, "rebuild", measured)
    monkeypatch.setattr(maintenance, "create_embedding", lambda settings: runner.embedder)
    encoded = runner.embedder.document_calls
    result = maintenance.execute(catalog, runner.settings, "delete", {"doc_ids": identifiers})
    assert calls == [1] and result["removed_count"] == 3 and result["index_ready"]
    # The kept text was encoded during import; removal reuses it instead of re-encoding.
    assert runner.embedder.document_calls == encoded
    assert all(catalog.document(value).deleted for value in identifiers)
    assert all(
        (source / name).is_file() for name in ("one.txt", "two.txt", "three.txt", "keep.txt")
    )
    assert len(catalog.snapshot().records()) == 1


@pytest.mark.parametrize("prune_fails", [False, True])
def test_removal_drops_removed_vectors_and_reuses_the_rest(context, monkeypatch, prune_fails):
    catalog, runner, source = context
    texts = {"keep.txt": "库存 AX-17 自编保留。", "gone.txt": "报销流程 自编移除。"}
    for name, text in texts.items():
        (source / name).write_text(text, encoding="utf-8")
    job = runner.jobs.create(source, list(texts), runner.spec)
    assert runner.run(job)["state"] == "succeeded"
    root = runner.settings.data_dir / "storage" / "indexes"
    old_generations = set((root / "generations").iterdir())
    gone = next(
        d["doc_id"]
        for d in catalog.corpus_descriptor()["documents"]
        if d["relative_path"] == "gone.txt"
    )
    if prune_fails:

        def fail(*args):
            raise sqlite3.OperationalError("synthetic")

        monkeypatch.setattr("kb_agent.retrieval.persistent.VectorCache.retain", fail)
    monkeypatch.setattr(maintenance, "create_embedding", lambda settings: runner.embedder)
    original = maintenance.rebuild
    monkeypatch.setattr(
        maintenance,
        "rebuild",
        lambda store, settings, **options: original(
            store,
            settings,
            **options | dict(indexes=IndexStore(settings.data_dir, client_factory=FakeFactory())),
        ),
    )
    encoded = runner.embedder.document_calls
    result = maintenance.execute(catalog, runner.settings, "delete", {"doc_ids": [gone]})
    assert result["removed_count"] == 1 and result["index_ready"]
    assert not old_generations & set((root / "generations").iterdir())
    cache = VectorCache(root, runner.embedder.fingerprint)
    try:
        assert cache.get(cache.key(texts["gone.txt"])) is None
        # A failed prune removes the whole cache instead, so the kept text is encoded again.
        kept = cache.get(cache.key(texts["keep.txt"]))
        assert kept is not None
    finally:
        cache.close()
    assert runner.embedder.document_calls == encoded + prune_fails


def test_batch_delete_prevalidates_and_failed_cleanup_keeps_every_tombstone(tmp_path, monkeypatch):
    with Catalog(tmp_path / "home", initialize=True) as catalog:
        identifiers = [register(catalog, tmp_path, path=f"self-{n}.txt").doc_id for n in range(3)]
        with pytest.raises(StorageError):
            delete_documents(catalog, [*identifiers, "f" * 32], tmp_path / "home")
        assert not any(catalog.document(value).deleted for value in identifiers)
        with monkeypatch.context() as patch:

            def fail(*args):
                raise StorageError("STORAGE_FAILED")

            patch.setattr("kb_agent.storage.maintenance.remove_owned", fail)
            with pytest.raises(StorageError, match="STORAGE_FAILED"):
                delete_documents(catalog, identifiers, tmp_path / "home")
        assert all(catalog.document(value).deleted for value in identifiers)
        delete_documents(catalog, identifiers, tmp_path / "home")
        assert all(catalog.document(value).deleted for value in identifiers)


def test_batch_metadata_patch_preserves_unselected_fields_and_rolls_back(tmp_path):
    with Catalog(tmp_path / "home", initialize=True) as catalog:
        identifiers = [register(catalog, tmp_path, path=f"self-{n}.txt").doc_id for n in range(2)]
        values = dict(
            report_type="original",
            project_stage="before",
            document_date="2026-10-01",
            business_version="v1",
        )
        for value in identifiers:
            metadata(catalog, value, values)
        before = catalog.snapshot().corpus_id
        assert update_metadata_batch(catalog, identifiers, {"project_stage": "after"}) == {
            "updated": 2
        }
        assert all(
            metadata(catalog, value) == dict(values, project_stage="after", project_name="")
            for value in identifiers
        )
        assert catalog.snapshot().corpus_id == before
        with pytest.raises(StorageError):
            update_metadata_batch(
                catalog, identifiers, {"report_type": "not saved", "document_date": "2026-02-31"}
            )
        assert all(metadata(catalog, value)["report_type"] == "original" for value in identifiers)
        catalog._connection.execute(
            "UPDATE documents SET deleted=1 WHERE doc_id=?", (identifiers[-1],)
        )
        with pytest.raises(StorageError):
            update_metadata_batch(catalog, identifiers, {"project_stage": "not saved"})
        assert metadata(catalog, identifiers[0])["project_stage"] == "after"


def test_batch_request_rejects_ambiguous_unconfirmed_and_invalid_sets():
    base = dict(action="delete", confirmed=True)
    for extra in (
        {"doc_ids": []},
        {"doc_ids": ["a" * 32] * 2},
        {"doc_ids": ["../bad"]},
        {"doc_ids": ["a" * 32], "doc_id": "b" * 32},
        {"doc_ids": ["a" * 32], "confirmed": False},
        {"doc_ids": [f"{n:032x}" for n in range(1001)]},
    ):
        with pytest.raises(ValidationError):
            MaintenanceRequest.model_validate({**base, **extra})
    assert MaintenanceRequest.model_validate(dict(base, doc_id="a" * 32)).doc_id
    assert MaintenanceRequest.model_validate(dict(base, doc_ids=["a" * 32])).doc_ids
    for patch in ({}, {"report_type": None}, {"private": "not allowed"}):
        with pytest.raises(ValidationError):
            BatchMetadataRequest.model_validate({"doc_ids": ["a" * 32], "patch": patch})


def test_global_search_filter_and_removed_count_apply_before_pagination(tmp_path):
    settings = LocalSettings(data_dir=tmp_path / "home")
    with Catalog(settings.data_dir, initialize=True) as catalog:
        for number in range(56):
            doc = register(catalog, tmp_path, path=f"authored-{number:02}.md")
            publish(catalog, doc)
        last = doc.doc_id
        catalog._connection.execute("UPDATE documents SET deleted=1 WHERE doc_id=?", (last,))
    library = LibraryService(settings)
    library._initialized = True
    try:
        assert library.state()["total"] == 55
        assert len(library.state()["documents"]) == 50
        hit = library.state(query="authored-00")
        assert hit["total"] == 1 and hit["documents"][0]["name"] == "authored-00.md"
        assert library.state(status="attention")["total"] == 0
        assert library.state(removed=True)["total"] == 1
        assert library.state(removed=True)["documents"][0]["deleted"] == 1
    finally:
        library.close()


def test_batch_metadata_http_uses_activity_gate_and_rejects_duplicate_ids(app_context):
    client, library, _, doc = app_context
    body = {"doc_ids": [doc], "patch": {"project_stage": "self-authored stage"}}
    assert library._activity.acquire(False)
    try:
        assert client.post("/library/documents/metadata", json=body).status_code == 409
    finally:
        library._activity.release()
    assert client.post("/library/documents/metadata", json=body).json() == {"updated": 1}
    assert (
        client.get(f"/library/documents/{doc}").json()["metadata"]["project_stage"]
        == "self-authored stage"
    )
    assert (
        client.post("/library/documents/metadata", json=dict(body, doc_ids=[doc, doc])).status_code
        == 422
    )
