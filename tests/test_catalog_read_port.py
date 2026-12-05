"""Catalog read transactions over temporary, self-authored SQLite fixtures."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from test_corpus import publish, register

from kb_agent.storage.catalog import Catalog
from kb_agent.storage.conversations import ConversationStore
from kb_agent.storage.database import StorageError
from kb_agent.storage.interfaces import CorpusCatalog, create_corpus_catalog


@pytest.fixture
def populated(tmp_path):
    directory = tmp_path / "catalog"
    with Catalog(directory, initialize=True) as catalog:
        document = register(catalog, tmp_path)
        publish(catalog, document)
        yield catalog, document, directory


def read_pair(catalog: CorpusCatalog):
    with catalog.read_transaction() as view:
        return view.corpus_descriptor(), view.snapshot()


def test_read_view_keeps_descriptor_and_content_consistent_during_concurrent_update(populated):
    catalog, document, directory = populated
    # WAL lets this fixture commit a writer while a reader retains its old view.
    # No persistent application setting or external database is changed.
    catalog._connection.execute("PRAGMA journal_mode=WAL")
    with Catalog(directory) as writer:
        with catalog.read_transaction() as view:
            before = view.corpus_descriptor()
            writer.rename_document(document.doc_id, "renamed.txt")
            snapshot = view.snapshot()
            assert snapshot.corpus_id == before["corpus_id"]
            assert snapshot.records()[0]["source"] == "synthetic.txt"
        after, latest = read_pair(catalog)
        assert after["corpus_id"] == latest.corpus_id != before["corpus_id"]
        assert latest.records()[0]["source"] == "renamed.txt"
    # Detached content outlives the SQL transaction and later metadata edits.
    assert snapshot.records()[0]["source"] == "synthetic.txt"


def test_success_yields_catalog_and_releases_transaction(populated):
    catalog, _, _ = populated
    with catalog.read_transaction() as view:
        assert view is catalog
        assert catalog._connection.in_transaction
        descriptor = view.corpus_descriptor()
        snapshot = view.snapshot()
        assert descriptor["corpus_id"] == snapshot.corpus_id
    assert not catalog._connection.in_transaction
    assert read_pair(catalog)[0] == descriptor


def test_failure_rolls_back_and_preserves_original_exception(populated):
    catalog, document, _ = populated
    before = catalog.corpus_descriptor()
    failure = RuntimeError("self-authored read operation failed")
    with pytest.raises(RuntimeError) as raised:
        with catalog.read_transaction():
            # The context is transaction grouping, not a write permission guard.
            catalog.rename_document(document.doc_id, "rolled-back.txt")
            raise failure
    assert raised.value is failure
    assert not catalog._connection.in_transaction
    descriptor, snapshot = read_pair(catalog)
    assert descriptor == before
    assert snapshot.records()[0]["source"] == "synthetic.txt"


def test_nested_failure_releases_savepoint_and_keeps_outer_transaction_usable(populated):
    catalog, document, _ = populated
    before = catalog.corpus_descriptor()
    with catalog.read_transaction():
        with pytest.raises(ValueError, match="self-authored nested failure"):
            with catalog.read_transaction():
                catalog.rename_document(document.doc_id, "nested-rollback.txt")
                raise ValueError("self-authored nested failure")
        assert catalog._connection.in_transaction
        assert catalog.corpus_descriptor() == before
        catalog.rename_document(document.doc_id, "outer-commit.txt")
    assert not catalog._connection.in_transaction
    descriptor, snapshot = read_pair(catalog)
    assert descriptor["corpus_id"] == snapshot.corpus_id != before["corpus_id"]
    assert snapshot.records()[0]["source"] == "outer-commit.txt"


def test_archive_membership_distinguishes_current_inactive_and_ordinary_documents(populated):
    catalog, doc, _ = populated
    assert catalog.archive_member_inactive(doc.doc_id) is False
    assert catalog.archive_member_inactive("unknown-synthetic-document") is False
    catalog._connection.execute("INSERT INTO archive_members VALUES (?, 1)", (doc.doc_id,))
    assert catalog.archive_member_inactive(doc.doc_id) is False
    catalog._connection.execute("UPDATE archive_members SET active=0 WHERE doc_id=?", (doc.doc_id,))
    assert catalog.archive_member_inactive(doc.doc_id) is True


def test_conversation_tombstone_only_revokes_its_associated_run(populated):
    catalog, _, directory = populated
    run_id = uuid4().hex
    with ConversationStore(directory) as store:
        conversation = store.create("Synthetic conversation")
        assert store.append(
            conversation["conversation_id"], generation=0, revision=0, run_id=run_id
        )
        assert catalog.run_conversation_deleted(run_id) is False
        assert store.delete(conversation["conversation_id"], conversation["revision"]) == [run_id]
    assert catalog.run_conversation_deleted(run_id) is True
    assert catalog.run_conversation_deleted(uuid4().hex) is False
    assert catalog.run_conversation_deleted(None) is False


def test_membership_queries_share_the_read_transaction_snapshot(populated):
    catalog, doc, directory = populated
    run_id = uuid4().hex
    with ConversationStore(directory) as store:
        conversation = store.create("Synthetic conversation")
        assert store.append(
            conversation["conversation_id"], generation=0, revision=0, run_id=run_id
        )
    catalog._connection.execute("INSERT INTO archive_members VALUES (?, 1)", (doc.doc_id,))
    catalog._connection.execute("PRAGMA journal_mode=WAL")
    with Catalog(directory) as writer:
        with catalog.read_transaction() as view:
            assert view.archive_member_inactive(doc.doc_id) is False
            writer._connection.execute("UPDATE archive_members SET active=0")
            writer._connection.execute("UPDATE conversations SET deleted=1")
            assert view.archive_member_inactive(doc.doc_id) is False
            assert view.run_conversation_deleted(run_id) is False
        assert catalog.archive_member_inactive(doc.doc_id) is True
        assert catalog.run_conversation_deleted(run_id) is True


@pytest.mark.parametrize("value", ["", " ", "x" * 257, 1, False, []])
@pytest.mark.parametrize("method", ["archive_member_inactive", "run_conversation_deleted"])
def test_membership_query_rejects_invalid_identity_values(populated, method, value):
    catalog, _, _ = populated
    with pytest.raises(StorageError, match="STORAGE_VALUE_INVALID"):
        getattr(catalog, method)(value)


@pytest.mark.parametrize("method", ["archive_member_inactive", "run_conversation_deleted"])
def test_membership_query_translates_driver_failures(populated, method):
    catalog, doc, _ = populated
    catalog.close()
    with pytest.raises(StorageError, match="STORAGE_FAILED"):
        getattr(catalog, method)(doc.doc_id)


def test_read_contract_import_does_not_load_driver_or_model_runtime():
    probe = """import builtins, sys
sys.path.insert(0, sys.argv[1])
original = builtins.__import__
blocked = {'sqlite3', 'chromadb', 'torch', 'transformers', 'kb_agent.config',
           'kb_agent.storage.catalog', 'kb_agent.storage.corpus'}
def checked(name, *args, **kwargs):
    if name in blocked or name.split('.')[0] in blocked:
        raise AssertionError('read contract imported a runtime dependency: ' + name)
    return original(name, *args, **kwargs)
builtins.__import__ = checked
from kb_agent.storage.interfaces import CorpusCatalog, create_corpus_catalog
assert callable(create_corpus_catalog)
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", probe, str(Path(__file__).resolve().parents[1] / "src")],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=20,
    )
    assert result.returncode == 0, result.stderr


def test_default_factory_opens_current_metadata_without_source_reads(populated, monkeypatch):
    catalog, doc, directory = populated
    monkeypatch.setattr(Path, "open", lambda *a, **k: pytest.fail("source opened"))
    with create_corpus_catalog(SimpleNamespace(data_dir=directory)) as reader:
        with reader.read_transaction() as view:
            assert view.document(doc.doc_id) == catalog.document(doc.doc_id)
            assert view.source(doc.source_id) == catalog.source(doc.source_id)
            assert view.snapshot().corpus_id == view.corpus_descriptor()["corpus_id"]


def test_default_factory_never_initializes_or_migrates_metadata(tmp_path, monkeypatch):
    from kb_agent.storage import database

    directory = tmp_path / "synthetic-data"
    settings = SimpleNamespace(data_dir=directory)
    with pytest.raises(StorageError, match="STORAGE_NOT_INITIALIZED"):
        create_corpus_catalog(settings)
    assert not directory.exists()
    with Catalog(directory, initialize=True):
        pass
    path = directory / "storage/metadata.sqlite3"
    before = path.read_bytes()
    monkeypatch.setattr(
        database,
        "MIGRATIONS",
        (*database.MIGRATIONS, (999, ("CREATE TABLE forbidden_migration (value TEXT)",))),
    )
    with pytest.raises(StorageError, match="STORAGE_MIGRATION_REQUIRED"):
        create_corpus_catalog(settings)
    assert path.read_bytes() == before
    assert not (directory / "storage/backups").exists()
