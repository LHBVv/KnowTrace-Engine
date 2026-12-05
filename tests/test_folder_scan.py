"""Metadata-only previews of self-authored folders; no real models or customer data."""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.config import LocalSettings
from kb_agent.ingestion import folder_scan
from kb_agent.ingestion.folder_scan import scan_folder, scan_options
from kb_agent.storage.catalog import Catalog
from kb_agent.storage.database import StorageError


def test_preview_only_metadata_prunes_exclusions_secrets_deleted_files_and_links(
    tmp_path, monkeypatch
):
    root = tmp_path / "self-authored"
    for name in [
        "ok.txt",
        "nested/ok.md",
        "excluded/never.txt",
        ".env/never.txt",
        "linked/never.txt",
        "blocked.txt",
        "large.txt",
        "unsupported.bin",
    ]:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic" * (5 if name == "large.txt" else 1), encoding="utf-8")
    settings = LocalSettings(data_dir=tmp_path / "home", max_file_bytes=10)
    linked = folder_scan.linked
    monkeypatch.setattr(folder_scan, "linked", lambda p: p.name == "linked" or linked(p))
    scandir = os.scandir

    def guarded(path):
        assert Path(path).name not in {"excluded", ".env", "linked"}
        return scandir(path)

    monkeypatch.setattr(folder_scan.os, "scandir", guarded)
    with Catalog(settings.data_dir, initialize=True) as catalog:
        source = catalog.register_source(root)
        doc = catalog.register_document(source.source_id, "blocked.txt")
        catalog._connection.execute("UPDATE documents SET deleted=1 WHERE doc_id=?", (doc.doc_id,))
        before = catalog.summary()
        # The scanner must not open/hash/parse any original, including selected files.
        monkeypatch.setattr(Path, "open", lambda *a, **k: pytest.fail("Preview read a file"))
        result = scan_folder(
            root, settings=settings, catalog=catalog, exclude_patterns=["excluded/"]
        )
        assert [f["name"] for f in result["files"]] == ["nested/ok.md", "ok.txt"]
        assert result["total_bytes"] == 18 and result["complete"]
        assert result["skipped_counts"] == {
            "restricted": 3,
            "excluded": 1,
            "size_limit": 1,
            "unsupported": 1,
        }
        assert catalog.summary() == before
        shallow = scan_folder(
            root, settings=settings, catalog=catalog, recursive=False, exclude_patterns=["*.txt"]
        )
        assert not shallow["files"] and shallow["skipped_counts"]["subfolder"] >= 1


@pytest.mark.parametrize(
    "limit,value", [("MAX_FILES", 1), ("MAX_ENTRIES", 1), ("MAX_SECONDS", 0), ("MAX_DEPTH", 0)]
)
def test_limits_report_incomplete_instead_of_silent_truncation(tmp_path, monkeypatch, limit, value):
    root = tmp_path / "synthetic"
    (root / "nested").mkdir(parents=True)
    for name in ["a.txt", "b.txt", "nested/c.txt"]:
        (root / name).write_text("self-authored", encoding="utf-8")
    settings = LocalSettings(data_dir=tmp_path / "home")
    monkeypatch.setattr(folder_scan, limit, value)
    with Catalog(settings.data_dir, initialize=True) as catalog:
        assert not scan_folder(root, settings=settings, catalog=catalog)["complete"]


@pytest.mark.parametrize(
    "patterns",
    [["../escape"], ["C:/outside"], ["/outside"], ["a//b"], ["."], ["x"] * 21, ["x" * 129]],
)
def test_options_reject_nonrelative_or_unbounded_patterns(patterns):
    with pytest.raises(StorageError, match="SCAN_OPTIONS_INVALID"):
        scan_options(True, patterns)


def test_relative_exclusions_and_inaccessible_directory_are_visible(tmp_path, monkeypatch):
    root = tmp_path / "synthetic"
    for name in ["a/old.txt", "a/current.md", "unavailable/a.txt"]:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("self-authored", encoding="utf-8")
    settings = LocalSettings(data_dir=tmp_path / "home")
    scandir = os.scandir

    def unavailable(path):
        if Path(path).name == "unavailable":
            raise PermissionError
        return scandir(path)

    monkeypatch.setattr(folder_scan.os, "scandir", unavailable)
    with Catalog(settings.data_dir, initialize=True) as catalog:
        result = scan_folder(root, settings=settings, catalog=catalog, exclude_patterns=["a/*.txt"])
        assert [f["name"] for f in result["files"]] == ["a/current.md"]
        assert result["skipped_counts"] == {"excluded": 1, "unavailable": 1}
