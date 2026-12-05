"""ZIP imports use only self-authored archives and synthetic embeddings."""

import os
import stat
import struct
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_import_pipeline import ImportEmbedding
from test_persistent_index import FakeFactory

from kb_agent.config import LocalSettings
from kb_agent.ingestion import zip_source
from kb_agent.ingestion.import_pipeline import ImportRunner
from kb_agent.ingestion.import_source import ImportFailure
from kb_agent.ingestion.zip_source import preview_zip, selected_payloads
from kb_agent.qa.library_access import LibraryAccess
from kb_agent.retrieval.library import LibraryQueryError
from kb_agent.retrieval.persistent import IndexStore
from kb_agent.storage.catalog import Catalog
from kb_agent.storage.database import StorageError


def write_zip(path, names=("a.txt", "目录/b.md")):
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        for name in names:
            archive.writestr(name, "Self-authored AX-17 document " + name)


@pytest.fixture
def context(tmp_path):
    path = tmp_path / "自编.zip"
    write_zip(path)
    settings = LocalSettings(data_dir=tmp_path / "home")
    with Catalog(settings.data_dir, initialize=True) as catalog:
        runner = ImportRunner(
            catalog,
            settings,
            ImportEmbedding(),
            indexes=IndexStore(settings.data_dir, client_factory=FakeFactory()),
        )
        yield path, settings, catalog, runner


def enqueue(context, names=None):
    path, settings, catalog, runner = context
    preview = preview_zip(path, settings=settings, exclude_patterns=[])
    names = names if names is not None else [f["name"] for f in preview["files"]]
    job = runner.jobs.create_archive(path, names, runner.spec, preview["version"])
    return job


def test_preview_does_not_open_members_and_filters_excluded_paths(context, monkeypatch):
    path, settings, catalog, _ = context
    write_zip(path, ("a.txt", "exclude/secret.md", "nested.zip", "image.png"))
    with monkeypatch.context() as patched:
        patched.setattr(
            ZipFile, "open", lambda *a, **k: pytest.fail("Preview opened member payload")
        )
        result = preview_zip(path, settings=settings, exclude_patterns=["exclude/"])
    assert [f["name"] for f in result["files"]] == ["a.txt"]
    assert result["skipped_counts"] == {"excluded": 1, "nested_archive": 1, "image": 1}
    assert catalog.summary()["documents"] == 0


def test_real_parser_selected_members_reuse_identity_and_never_publish_temporary_paths(context):
    path, _, catalog, runner = context
    first = enqueue(context)
    assert runner.run(first)["state"] == "succeeded"
    rows = catalog.snapshot().records()
    assert len(rows) == 2 and all(row["source"].startswith(path.name + " → ") for row in rows)
    assert all(
        row["archive_path"] == str(path) and "staging" not in row["source_path"] for row in rows
    )
    ids = {row["source_id"] for row in rows}
    second = enqueue(context)
    calls = runner.embedder.chunk_calls
    assert runner.run(second)["state"] == "succeeded"
    assert runner.embedder.chunk_calls == calls
    assert {row["source_id"] for row in catalog.snapshot().records()} == ids
    assert catalog.summary()["documents"] == 2


def test_member_rename_in_same_package_keeps_identity(context):
    path, _, catalog, runner = context
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("before.txt", "Same self-authored content")
    assert runner.run(enqueue(context))["state"] == "succeeded"
    identifier = catalog.snapshot().records()[0]["doc_id"]
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("after.txt", "Same self-authored content")
    assert runner.run(enqueue(context))["state"] == "succeeded"
    assert catalog.summary()["documents"] == 1
    record = catalog.snapshot().records()[0]
    assert record["doc_id"] == identifier and record["archive_member"] == "after.txt"


def test_new_selection_removes_old_members_and_old_job_cannot_revive_them(context):
    path, _, catalog, runner = context
    first = enqueue(context)
    runner.run(first)
    # Simulate interrupted indexing after both members published.
    catalog._connection.execute(
        "UPDATE import_jobs SET state='retryable_failed' WHERE job_id=?", (first,)
    )
    write_zip(path, ("a.txt", "new.md"))
    newer = enqueue(context, ["a.txt"])
    assert not catalog.snapshot().records()
    assert runner.run(newer)["state"] == "succeeded"
    assert [r["archive_member"] for r in catalog.snapshot().records()] == ["a.txt"]
    assert runner.run(first)["error_code"] == "IMPORT_ARCHIVE_CHANGED"
    assert [r["archive_member"] for r in catalog.snapshot().records()] == ["a.txt"]


def test_resume_checks_selected_payloads_even_when_file_stamp_and_directory_are_unchanged(context):
    path, settings, catalog, runner = context
    with ZipFile(path, "w", compression=ZIP_STORED) as archive:
        archive.writestr("a.txt", "synthetic AAA content")
    job = enqueue(context)
    frozen = runner.jobs.archive(job)
    payloads = selected_payloads(path, ["a.txt"], settings=settings, version=frozen["version"])
    runner.jobs.freeze_payloads(job, payloads)
    before = path.stat()
    raw = path.read_bytes().replace(b"synthetic AAA content", b"synthetic BBB content")
    path.write_bytes(raw)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    result = runner.run(job)
    assert result["error_code"] == "IMPORT_ARCHIVE_CHANGED" and not catalog.snapshot().records()


def test_unselected_members_are_never_opened_during_import(context, monkeypatch):
    _, _, catalog, runner = context
    job = enqueue(context, ["a.txt"])
    original = ZipFile.open

    def guarded(self, info, *args, **kwargs):
        assert getattr(info, "filename", info) == "a.txt"
        return original(self, info, *args, **kwargs)

    monkeypatch.setattr(ZipFile, "open", guarded)
    assert runner.run(job)["state"] == "succeeded"
    assert len(catalog.snapshot().records()) == 1


@pytest.mark.parametrize(
    "names",
    [
        ("../escape.txt",),
        ("C:/escape.txt",),
        ("NUL.txt",),
        ("a.txt", "A.TXT"),
        ("dir", "dir/a.txt"),
        ("/absolute.txt",),
    ],
)
def test_unsafe_or_colliding_names_reject_whole_preview(context, names):
    path, settings, _, _ = context
    write_zip(path, names)
    with pytest.raises(ImportFailure, match="IMPORT_ARCHIVE_PATH_INVALID"):
        preview_zip(path, settings=settings, exclude_patterns=[])


def test_limits_before_zipfile_allocation_and_special_entries_are_reported(context, monkeypatch):
    path, settings, _, _ = context
    with monkeypatch.context() as patched:
        patched.setattr(zip_source, "MAX_MEMBERS", 1)
        patched.setattr(
            zip_source, "ZipFile", lambda *a: pytest.fail("Allocated archive before bounded check")
        )
        with pytest.raises(ImportFailure, match="IMPORT_ARCHIVE_LIMIT"):
            preview_zip(path, settings=settings, exclude_patterns=[])
    info = ZipInfo("link.txt")
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    with ZipFile(path, "w") as archive:
        archive.writestr(info, "target.txt")
        archive.writestr("nested.zip", "synthetic")
        archive.writestr("ok.md", "synthetic")
    result = preview_zip(path, settings=settings, exclude_patterns=[])
    assert result["skipped_counts"] == {"archive_link": 1, "nested_archive": 1}
    raw = bytearray(path.read_bytes())
    offset = raw.rfind(b"PK\x05\x06")
    struct.pack_into("<H", raw, offset + 4, 1)
    path.write_bytes(raw)
    with pytest.raises(ImportFailure, match="IMPORT_ARCHIVE_UNSUPPORTED"):
        preview_zip(path, settings=settings, exclude_patterns=[])


def test_zip64_locator_hidden_in_entry_comment_cannot_override_bounds(context, monkeypatch):
    path, settings, _, _ = context
    info = ZipInfo("a.txt")
    info.comment = struct.pack("<4sIQI", b"PK\x06\x07", 0, 0, 1)
    with ZipFile(path, "w") as archive:
        archive.writestr(info, "self-authored")
    monkeypatch.setattr(
        zip_source, "ZipFile", lambda *a: pytest.fail("ZIP64 bypass reached allocator")
    )
    with pytest.raises(ImportFailure, match="IMPORT_ARCHIVE_UNSUPPORTED"):
        preview_zip(path, settings=settings, exclude_patterns=[])


@pytest.mark.parametrize("offset,value", [(6, 1), (8, 12)])
def test_local_header_mismatch_rejected_before_member_open(context, monkeypatch, offset, value):
    path, settings, _, _ = context
    raw = bytearray(path.read_bytes())
    struct.pack_into("<H", raw, offset, value)
    path.write_bytes(raw)
    preview = preview_zip(path, settings=settings, exclude_patterns=[])
    monkeypatch.setattr(
        ZipFile, "open", lambda *a, **k: pytest.fail("Invalid local header opened payload")
    )
    with pytest.raises(ImportFailure, match="IMPORT_ARCHIVE_INVALID"):
        selected_payloads(path, ["a.txt"], settings=settings, version=preview["version"])


def test_regular_and_archive_source_identity_cannot_cross_or_hide_old_documents(context):
    path, settings, catalog, runner = context
    ordinary = runner.jobs.create(path.parent, [path.name + "/a.txt"], runner.spec)
    prior = runner.jobs.items(ordinary)[0]
    before = catalog.summary()
    with pytest.raises(StorageError, match="IMPORT_ARCHIVE_IDENTITY_CONFLICT"):
        enqueue(context, ["a.txt"])
    assert catalog.summary() == before
    assert not catalog._connection.execute("SELECT * FROM archive_sources").fetchall()
    assert not catalog._connection.execute("SELECT * FROM archive_members").fetchall()
    assert catalog.document(prior["doc_id"]).source_id == prior["source_id"]
    another = path.with_name("another.zip")
    write_zip(another, ["a.txt"])
    preview = preview_zip(another, settings=settings, exclude_patterns=[])
    runner.jobs.create_archive(another, ["a.txt"], runner.spec, preview["version"])
    before = catalog.summary()
    with pytest.raises(StorageError, match="IMPORT_ARCHIVE_IDENTITY_CONFLICT"):
        runner.jobs.create(another.parent, [another.name + "/a.txt"], runner.spec)
    assert catalog.summary() == before


def test_deleted_archive_member_blocks_current_and_frozen_references(context):
    _, settings, catalog, runner = context
    assert runner.run(enqueue(context))["state"] == "succeeded"
    repository = catalog.snapshot()
    access = LibraryAccess(settings)
    run = {
        "corpus": "library",
        "sent_catalog": [
            {"metadata": row, "equivalent_sources": []} for row in repository.records()
        ],
    }
    access.current(repository.corpus_id)
    access.historical(run)
    catalog._connection.execute(
        "UPDATE documents SET deleted=1 WHERE doc_id=?", (repository.records()[0]["doc_id"],)
    )
    with pytest.raises(LibraryQueryError):
        access.current(repository.corpus_id)
    with pytest.raises(LibraryQueryError, match="LIBRARY_ACCESS_BLOCKED"):
        access.historical(run)


def test_crc_failure_is_per_member_and_keeps_other_successful_members(context):
    path, _, catalog, runner = context
    with ZipFile(path, "w", compression=ZIP_STORED) as archive:
        archive.writestr("a.txt", "synthetic AAA content")
        archive.writestr("b.txt", "self-authored healthy member")
    path.write_bytes(path.read_bytes().replace(b"synthetic AAA content", b"synthetic BBB content"))
    job = enqueue(context)
    result = runner.run(job)
    assert result["state"] == "completed_with_errors"
    assert result["counts"]["succeeded"] == 1 and result["counts"]["permanent_failed"] == 1
    assert [row["archive_member"] for row in catalog.snapshot().records()] == ["b.txt"]


def test_changed_case_member_reuses_original_identity(context):
    path, _, catalog, runner = context
    assert runner.run(enqueue(context, ["a.txt"]))["state"] == "succeeded"
    original = catalog.snapshot().records()[0]["source_id"]
    write_zip(path, ["A.TXT"])
    assert runner.run(enqueue(context, ["A.TXT"]))["state"] == "succeeded"
    assert catalog.snapshot().records()[0]["source_id"] == original


def test_schema4_upgrade_preserves_ordinary_corpus_identity_and_backs_up(tmp_path, monkeypatch):
    import hashlib
    import json

    from test_corpus import HistoricalCatalog, publish, register

    from kb_agent.storage import database

    data_dir = tmp_path / "home"
    with monkeypatch.context() as patched:
        patched.setattr(database, "MIGRATIONS", database.MIGRATIONS[:4])
        with HistoricalCatalog(data_dir, initialize=True) as catalog:
            doc = register(catalog, tmp_path)
            publish(catalog, doc)
            before = [
                dict(row)
                for row in catalog._connection.execute(
                    "SELECT d.doc_id,d.current_revision,d.relative_path,s.root_path,v.parser_version,v.chunker_version,v.embedding_version,c.content_digest FROM documents d JOIN sources s ON s.source_id=d.source_id JOIN document_versions v ON v.doc_id=d.doc_id AND v.revision=d.current_revision JOIN version_contents c ON c.doc_id=v.doc_id AND c.revision=v.revision ORDER BY d.doc_id"
                )
            ]
    expected = (
        "corpus_"
        + hashlib.sha256(
            json.dumps(before, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
    )
    with Catalog(data_dir, initialize=True) as upgraded:
        assert upgraded.snapshot().corpus_id == expected
        assert upgraded.corpus_descriptor()["corpus_id"] == expected
        assert upgraded.summary()["schema_version"] == database.MIGRATIONS[-1][0]
    assert len(list((data_dir / "storage/backups").glob("metadata-v4-*.sqlite3"))) == 1
