"""Synthetic metadata only: no source files, models, network, or customer data."""

import hashlib
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.storage import database
from kb_agent.storage.catalog import Catalog
from kb_agent.storage.cli import main
from kb_agent.storage.database import StorageError

DIGEST = hashlib.sha256(b"synthetic document version one").hexdigest()
VERSIONS = dict(parser_version="plain-v1", chunker_version="350-50-v1", embedding_version="test-v1")
SCHEMA_VERSION = database.MIGRATIONS[-1][0]


@pytest.fixture
def catalog(tmp_path):
    with Catalog(tmp_path / "data", initialize=True) as result:
        yield result


def document(catalog, tmp_path):
    source = catalog.register_source(tmp_path / "nonexistent-source")
    doc = catalog.register_document(source.source_id, "folder/synthetic.txt")
    return doc


def test_restart_keeps_identity_versions_and_counts(tmp_path):
    with Catalog(tmp_path / "data", initialize=True) as first:
        doc = document(first, tmp_path)
        updated = first.record_version(doc.doc_id, DIGEST, **VERSIONS)
        first.set_processing_state(doc.doc_id, "succeeded", expected_revision=1)
    with Catalog(tmp_path / "data", initialize=True) as reopened:
        assert reopened.document(doc.doc_id).current_revision == 1
        assert reopened.document(doc.doc_id).processing_state == "succeeded"
        assert reopened.versions(doc.doc_id)[0].content_sha256 == DIGEST
        assert updated.doc_id == doc.doc_id
        assert reopened.summary() == dict(
            schema_version=SCHEMA_VERSION,
            sources=1,
            documents=1,
            document_versions=1,
            positions=0,
            chunks=0,
        )
    assert not (tmp_path / "data/storage/backups").exists()


def test_registration_is_idempotent_and_preserves_processing(catalog, tmp_path):
    doc = document(catalog, tmp_path)
    assert doc.current_revision == 0
    assert catalog.register_document(doc.source_id, "FOLDER\\SYNTHETIC.TXT") == doc
    root = catalog.source(doc.source_id).root_path
    assert catalog.register_source(root.upper()).source_id == doc.source_id
    current = catalog.record_version(doc.doc_id, DIGEST, **VERSIONS)
    assert catalog.register_document(doc.source_id, doc.relative_path) == current


def test_explicit_rename_and_relocation_preserve_id_and_history(catalog, tmp_path):
    doc = document(catalog, tmp_path)
    catalog.record_version(doc.doc_id, DIGEST, **VERSIONS)
    renamed = catalog.rename_document(doc.doc_id, "renamed/report.txt")
    relocated = catalog.relocate_source(doc.source_id, tmp_path / "moved-source")
    assert renamed.doc_id == doc.doc_id and renamed.current_revision == 1
    assert relocated.source_id == doc.source_id
    assert catalog.register_document(doc.source_id, "renamed/report.txt").doc_id == doc.doc_id
    assert len(catalog.versions(doc.doc_id)) == 1


def test_same_content_at_two_paths_is_not_automatically_merged(catalog, tmp_path):
    first = document(catalog, tmp_path)
    second = catalog.register_document(first.source_id, "copy.txt")
    for doc in (first, second):
        catalog.record_version(doc.doc_id, DIGEST, **VERSIONS)
    assert first.doc_id != second.doc_id
    assert catalog.summary()["documents"] == 2
    with pytest.raises(StorageError, match="STORAGE_CONFLICT"):
        catalog.rename_document(second.doc_id, first.relative_path)
    assert catalog.document(second.doc_id).relative_path == "copy.txt"


def test_repeated_versions_are_noops_but_changed_fingerprints_and_reverts_are_new(
    catalog, tmp_path
):
    doc = document(catalog, tmp_path)
    catalog.record_version(doc.doc_id, DIGEST, **VERSIONS)
    done = catalog.set_processing_state(doc.doc_id, "succeeded", expected_revision=1)
    assert catalog.record_version(doc.doc_id, DIGEST, **VERSIONS) == done
    new_digest = hashlib.sha256(b"changed synthetic text").hexdigest()
    changed = catalog.record_version(doc.doc_id, new_digest, **VERSIONS)
    assert changed.current_revision == 2 and changed.processing_state == "pending"
    rebuilt = catalog.record_version(
        doc.doc_id, new_digest, **{**VERSIONS, "embedding_version": "test-v2"}
    )
    assert rebuilt.current_revision == 3
    reverted = catalog.record_version(doc.doc_id, DIGEST, **VERSIONS)
    assert reverted.current_revision == 4
    assert [v.revision for v in catalog.versions(doc.doc_id)] == [1, 2, 3, 4]


@pytest.mark.parametrize("authorization", ["pending", "denied"])
def test_legacy_authorization_does_not_block_processing_or_open_sources(
    catalog, tmp_path, monkeypatch, authorization
):
    doc = document(catalog, tmp_path)
    # Old columns remain readable; they no longer authorize application behavior.
    catalog._connection.execute(
        "UPDATE documents SET authorization=? WHERE doc_id=?", (authorization, doc.doc_id)
    )
    monkeypatch.setattr(Path, "open", lambda *a, **k: pytest.fail("source opened"))
    monkeypatch.setattr(hashlib, "sha256", lambda *a, **k: pytest.fail("source hashed"))
    catalog.record_version(doc.doc_id, DIGEST, **VERSIONS)
    completed = catalog.set_processing_state(doc.doc_id, "succeeded", expected_revision=1)
    assert completed.processing_state == "succeeded"
    assert len(catalog.versions(doc.doc_id)) == 1


def test_deleted_document_cannot_accept_processing_results(catalog, tmp_path):
    doc = document(catalog, tmp_path)
    catalog.record_version(doc.doc_id, DIGEST, **VERSIONS)
    catalog.set_processing_state(doc.doc_id, "succeeded", expected_revision=1)
    catalog._connection.execute("UPDATE documents SET deleted=1 WHERE doc_id=?", (doc.doc_id,))
    assert catalog.document(doc.doc_id).processing_state == "succeeded"
    with pytest.raises(StorageError, match="DOCUMENT_DELETED"):
        catalog.set_processing_state(doc.doc_id, "succeeded", expected_revision=1)


def test_stale_processing_result_cannot_overwrite_new_version(catalog, tmp_path):
    doc = document(catalog, tmp_path)
    catalog.record_version(doc.doc_id, DIGEST, **VERSIONS)
    catalog.record_version(doc.doc_id, DIGEST, **{**VERSIONS, "parser_version": "plain-v2"})
    with pytest.raises(StorageError, match="DOCUMENT_VERSION_CONFLICT"):
        catalog.set_processing_state(doc.doc_id, "succeeded", expected_revision=1)
    assert catalog.document(doc.doc_id).processing_state == "pending"


def test_processing_errors_need_code_and_success_needs_version(catalog, tmp_path):
    doc = document(catalog, tmp_path)
    with pytest.raises(StorageError, match="DOCUMENT_VERSION_REQUIRED"):
        catalog.set_processing_state(doc.doc_id, "succeeded", expected_revision=0)
    with pytest.raises(StorageError, match="STORAGE_VALUE_INVALID"):
        catalog.set_processing_state(doc.doc_id, "retryable_failed", expected_revision=0)
    failed = catalog.set_processing_state(
        doc.doc_id, "retryable_failed", expected_revision=0, error_code="parse_timeout"
    )
    assert failed.error_code == "parse_timeout"
    retried = catalog.record_version(doc.doc_id, DIGEST, **VERSIONS)
    assert retried.error_code is None and retried.processing_state == "pending"


@pytest.mark.parametrize(
    "path",
    [
        "../x.txt",
        "C:/x.txt",
        "/x.txt",
        "\\\\server\\x",
        "a//b.txt",
        "a/./b",
        "x:stream",
        "CON.txt",
        "a. /b",
        "a./b",
    ],
)
def test_ambiguous_document_paths_rejected(catalog, tmp_path, path):
    source = catalog.register_source(tmp_path / "source")
    with pytest.raises(StorageError, match="STORAGE_VALUE_INVALID"):
        catalog.register_document(source.source_id, path)
    assert catalog.summary()["documents"] == 0


def test_foreign_keys_and_status_constraints_are_enforced(catalog):
    with pytest.raises(sqlite3.IntegrityError):
        catalog._connection.execute(
            "INSERT INTO documents(doc_id, source_id, relative_path, path_key) VALUES ('x', 'missing', 'x', 'x')"
        )


def test_distinct_unicode_paths_never_share_identity(catalog, tmp_path):
    first = catalog.register_source(tmp_path / "straße")
    second = catalog.register_source(tmp_path / "strasse")
    assert first.source_id != second.source_id
    one = catalog.register_document(first.source_id, "straße.txt")
    two = catalog.register_document(first.source_id, "strasse.txt")
    assert one.doc_id != two.doc_id
    mixed = catalog.register_document(first.source_id, "École.txt")
    assert catalog.register_document(first.source_id, "école.TXT").doc_id == mixed.doc_id


def test_interrupted_transaction_rolls_back_and_releases_lock(catalog):
    with pytest.raises(KeyboardInterrupt):
        with database.transaction(catalog._connection):
            catalog._connection.execute(
                "INSERT INTO sources (source_id, root_path, root_key) VALUES ('x', 'x', 'x')"
            )
            raise KeyboardInterrupt
    assert not catalog._connection.in_transaction
    assert catalog.summary()["sources"] == 0


def test_interrupted_initialization_closes_connection(tmp_path, monkeypatch):
    opened = []
    original = sqlite3.connect

    def track_connection(*args, **kwargs):
        connection = original(*args, **kwargs)
        opened.append(connection)
        return connection

    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(database.sqlite3, "connect", track_connection)
    monkeypatch.setattr(database, "schema_version", interrupt)
    with pytest.raises(KeyboardInterrupt):
        Catalog(tmp_path, initialize=True)
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        opened[0].execute("SELECT 1")


def test_partial_version_write_rolls_back(catalog, tmp_path):
    doc = document(catalog, tmp_path)
    catalog._connection.execute(
        "CREATE TRIGGER simulated_failure BEFORE UPDATE OF current_revision ON documents "
        "BEGIN SELECT RAISE(ABORT, 'synthetic private path must not escape'); END"
    )
    with pytest.raises(StorageError) as error:
        catalog.record_version(doc.doc_id, DIGEST, **VERSIONS)
    assert error.value.code == "STORAGE_CONFLICT"
    assert "private" not in str(error.value)
    assert catalog.document(doc.doc_id).current_revision == 0
    assert catalog.versions(doc.doc_id) == ()


def test_upgrade_backs_up_data_and_is_idempotent(tmp_path, monkeypatch):
    with Catalog(tmp_path, initialize=True) as first:
        doc = document(first, tmp_path)
    migration = (SCHEMA_VERSION + 1, ("CREATE TABLE synthetic_upgrade (value TEXT)",))
    monkeypatch.setattr(database, "MIGRATIONS", (*database.MIGRATIONS, migration))
    with pytest.raises(StorageError, match="STORAGE_MIGRATION_REQUIRED"):
        Catalog(tmp_path)
    with Catalog(tmp_path, initialize=True) as upgraded:
        assert upgraded.summary()["schema_version"] == SCHEMA_VERSION + 1
        assert upgraded.document(doc.doc_id) == doc
    backups = list((tmp_path / "storage/backups").glob("*.sqlite3"))
    assert len(backups) == 1
    connection = sqlite3.connect(backups[0])
    try:
        assert (
            connection.execute("SELECT max(version) FROM schema_version").fetchone()[0]
            == SCHEMA_VERSION
        )
        assert connection.execute("SELECT doc_id FROM documents").fetchone()[0] == doc.doc_id
        assert connection.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    finally:
        connection.close()
    with Catalog(tmp_path, initialize=True) as upgraded:
        assert upgraded.summary()["schema_version"] == SCHEMA_VERSION + 1
    assert list((tmp_path / "storage/backups").glob("*.sqlite3")) == backups


def test_failed_migration_rolls_back_ddl_and_preserves_original_version(tmp_path, monkeypatch):
    with Catalog(tmp_path, initialize=True) as first:
        doc = document(first, tmp_path)
    original = database.MIGRATIONS
    bad = (SCHEMA_VERSION + 1, ("CREATE TABLE partial_change (value TEXT)", "invalid SQL"))
    monkeypatch.setattr(database, "MIGRATIONS", (*original, bad))
    with pytest.raises(StorageError, match="STORAGE_FAILED"):
        Catalog(tmp_path, initialize=True)
    monkeypatch.setattr(database, "MIGRATIONS", original)
    with Catalog(tmp_path) as reopened:
        assert reopened.document(doc.doc_id) == doc
        assert reopened.summary()["schema_version"] == SCHEMA_VERSION
        assert not reopened._connection.execute(
            "SELECT name FROM sqlite_master WHERE name = 'partial_change'"
        ).fetchall()
    assert len(list((tmp_path / "storage/backups").glob("*.sqlite3"))) == 1


def test_failed_backup_prevents_migration(tmp_path, monkeypatch):
    with Catalog(tmp_path, initialize=True):
        pass
    original = database.MIGRATIONS
    monkeypatch.setattr(
        database, "MIGRATIONS", (*original, (SCHEMA_VERSION + 1, ("CREATE TABLE later (id INT)",)))
    )
    monkeypatch.setattr(
        database, "_backup", lambda *a: (_ for _ in ()).throw(OSError("private path"))
    )
    with pytest.raises(StorageError, match="STORAGE_FAILED"):
        Catalog(tmp_path, initialize=True)
    monkeypatch.setattr(database, "MIGRATIONS", original)
    with Catalog(tmp_path) as reopened:
        assert reopened.summary()["schema_version"] == SCHEMA_VERSION


def test_newer_schema_is_refused_without_changes(tmp_path):
    with Catalog(tmp_path, initialize=True) as current:
        current._connection.execute(
            "INSERT INTO schema_version VALUES (?, 'synthetic')", (SCHEMA_VERSION + 1,)
        )
    path = tmp_path / "storage/metadata.sqlite3"
    before = path.read_bytes()
    with pytest.raises(StorageError, match="STORAGE_SCHEMA_NEWER"):
        Catalog(tmp_path, initialize=True)
    assert path.read_bytes() == before
    assert not (tmp_path / "storage/backups").exists()


def test_unrelated_database_is_not_claimed(tmp_path):
    (tmp_path / "storage").mkdir()
    path = tmp_path / "storage/metadata.sqlite3"
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE unrelated (id INTEGER)")
    connection.close()
    before = path.read_bytes()
    with pytest.raises(StorageError, match="STORAGE_SCHEMA_INVALID"):
        Catalog(tmp_path, initialize=True)
    assert path.read_bytes() == before


def test_cli_status_does_not_initialize_or_print_local_paths(tmp_path, capsys):
    private = tmp_path / "synthetic-private-directory"
    assert main(["status", "--data-dir", str(private)]) == 1
    assert json.loads(capsys.readouterr().out) == {"error": "STORAGE_NOT_INITIALIZED"}
    assert not private.exists()
    assert main(["init", "--data-dir", str(private)]) == 0
    assert json.loads(capsys.readouterr().out)["schema_version"] == SCHEMA_VERSION
    assert main(["status", "--data-dir", str(private)]) == 0
    assert "private" not in capsys.readouterr().out


def test_unified_cli_restart_in_fresh_process(tmp_path):
    src = str(Path(__file__).resolve().parents[1] / "src")
    probe = "import runpy,sys; sys.path.insert(0,sys.argv.pop(1)); runpy.run_module('kb_agent',run_name='__main__')"
    for operation in ("init", "status"):
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                probe,
                src,
                "catalog",
                operation,
                "--data-dir",
                str(tmp_path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=20,
        )
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout)["schema_version"] == SCHEMA_VERSION
    assert not (tmp_path / "storage/backups").exists()
