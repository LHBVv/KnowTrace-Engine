"""Owned lifecycle operations. The caller closes readers and holds import_lock."""

import hashlib
import heapq
import json
import re
import shutil
import time
import unicodedata
from datetime import date
from pathlib import Path
from uuid import uuid4

from kb_agent.ingestion.paths import checked_source
from kb_agent.storage.catalog import _path_key
from kb_agent.storage.database import StorageError, checked_local_path, transaction

LEGACY_FIELDS = ("report_type", "project_stage", "document_date", "business_version")
FIELDS = (*LEGACY_FIELDS, "project_name")
ACTIONS = {
    "delete",
    "delete_run",
    "rebuild",
    "migrate",
    "duplicates",
}


def document_ids(values):
    """Bounded, unique IDs; validate the entire set before any write."""
    if (
        type(values) is not list
        or not 1 <= len(values) <= 1000
        or any(
            type(value) is not str or not re.fullmatch(r"[0-9a-f]{32}", value) for value in values
        )
        or len(set(values)) != len(values)
    ):
        raise StorageError("MAINTENANCE_REQUEST_INVALID")
    return values


def delete_ids(params):
    params = dict(params)
    client_action = params.pop("client_action_id", None)
    if client_action is not None and (
        type(client_action) is not str or not re.fullmatch(r"[0-9a-f]{32}", client_action)
    ):
        raise StorageError("MAINTENANCE_REQUEST_INVALID")
    if set(params) == {"doc_id"}:
        return document_ids([params["doc_id"]])
    if set(params) == {"doc_ids"}:
        return document_ids(params["doc_ids"])
    raise StorageError("MAINTENANCE_REQUEST_INVALID")


def metadata(catalog, doc_id, values=None):
    doc = catalog.document(doc_id)
    if doc.deleted:
        raise StorageError("DOCUMENT_DELETED")
    if values is not None:
        if set(values) == set(LEGACY_FIELDS):
            values = {**metadata(catalog, doc_id), **values}
        if set(values) != set(FIELDS) or any(
            type(v) is not str or len(v) > 120 or any(ord(c) < 32 for c in v)
            for v in values.values()
        ):
            raise StorageError("DOCUMENT_METADATA_INVALID")
        if values["document_date"]:
            try:
                if (
                    date.fromisoformat(values["document_date"]).isoformat()
                    != values["document_date"]
                ):
                    raise ValueError
            except ValueError:
                raise StorageError("DOCUMENT_METADATA_INVALID") from None
        with transaction(catalog._connection):
            catalog._connection.execute(
                "INSERT INTO document_metadata(doc_id,report_type,project_stage,document_date,business_version,project_name) "
                "VALUES (?,?,?,?,?,?) ON CONFLICT(doc_id) DO UPDATE SET report_type=excluded.report_type,project_stage=excluded.project_stage,document_date=excluded.document_date,business_version=excluded.business_version,project_name=excluded.project_name",
                (doc_id, *(values[k] for k in FIELDS)),
            )
    row = catalog._connection.execute(
        "SELECT * FROM document_metadata WHERE doc_id=?", (doc_id,)
    ).fetchone()
    return {k: row[k] if row else "" for k in FIELDS}


def update_metadata_batch(catalog, identifiers, patch):
    identifiers = document_ids(identifiers)
    if type(patch) is not dict or not patch or not set(patch) <= set(FIELDS):
        raise StorageError("DOCUMENT_METADATA_INVALID")
    # An outer transaction makes a bad date/deleted member roll back every edit.
    with transaction(catalog._connection):
        for identifier in identifiers:
            current = metadata(catalog, identifier)
            metadata(catalog, identifier, {**current, **patch})
    return {"updated": len(identifiers)}


def remove_owned(path, root):
    """Never follow a link or remove the root itself; validate every descendant."""
    path, root = checked_local_path(path), checked_local_path(root)
    if not path.is_relative_to(root) or path == root:
        raise StorageError("MAINTENANCE_PATH_INVALID")
    if not path.exists():
        return
    if path.is_dir():
        for directory, dirs, files in path.walk(follow_symlinks=False):
            for name in dirs + files:
                checked_local_path(directory / name)
        shutil.rmtree(path)
    else:
        path.unlink()


def clean_staging(data_dir):
    root = checked_local_path(data_dir / "storage")
    for name, prefix in (
        ("library-staging", "operation-"),
        ("import-staging", "parse-"),
    ):
        directory = checked_local_path(root / name)
        if not directory.exists():
            continue
        for child in directory.iterdir():
            if not child.name.startswith(prefix) or not checked_local_path(child).is_dir():
                raise StorageError("LIBRARY_CLEANUP_FAILED")
            for attempt in range(4):
                try:
                    remove_owned(child, root)
                    break
                except OSError:
                    if attempt == 3:
                        raise StorageError("LIBRARY_CLEANUP_FAILED") from None
                    time.sleep(0.05 * (attempt + 1))


def delete_document(catalog, doc_id, data_dir):
    return delete_documents(catalog, [doc_id], data_dir)


def remove_revision_content(catalog, revisions):
    """Remove exact indexed revisions. Keep document identity and its revision counter."""
    connection = catalog._connection
    with transaction(connection):
        connection.executemany(
            "DELETE FROM chunks WHERE position_id IN "
            "(SELECT position_id FROM positions WHERE doc_id=? AND revision=?)",
            revisions,
        )
        for table in ("positions", "version_skips", "version_contents"):
            connection.executemany(f"DELETE FROM {table} WHERE doc_id=? AND revision=?", revisions)
        connection.executemany(
            "UPDATE documents SET processing_state='skipped', error_code=NULL "
            "WHERE doc_id=? AND current_revision=? AND deleted=0",
            revisions,
        )


def delete_documents(catalog, identifiers, data_dir, *, fingerprint=None):
    identifiers = document_ids(identifiers)
    for identifier in identifiers:
        catalog.document(identifier)
    # Commit tombstone first. Failure or process death can never resurrect content.
    with transaction(catalog._connection):
        catalog._connection.executemany(
            "UPDATE documents SET deleted=1 WHERE doc_id=?", ((value,) for value in identifiers)
        )
    marks = ",".join("?" for _ in identifiers)
    with transaction(catalog._connection):
        catalog._connection.execute(
            "DELETE FROM chunks WHERE position_id IN "
            f"(SELECT position_id FROM positions WHERE doc_id IN ({marks}))",
            identifiers,
        )
        catalog._connection.execute(f"DELETE FROM positions WHERE doc_id IN ({marks})", identifiers)
        catalog._connection.execute(
            f"DELETE FROM version_skips WHERE doc_id IN ({marks})", identifiers
        )
        catalog._connection.execute(
            f"DELETE FROM version_contents WHERE doc_id IN ({marks})", identifiers
        )
    # Every prior generation may contain the removed text, including keyword rows.
    indexes = Path(data_dir) / "storage" / "indexes"
    if fingerprint is None:
        remove_owned(indexes, data_dir)
        return
    for name in ("generations", "refs"):
        remove_owned(indexes / name, data_dir)
    # Vectors hold no text, but removed content keeps none: only rows the remaining
    # snapshot needs survive, so the rebuild avoids re-encoding the whole library.
    try:
        from kb_agent.retrieval.persistent import retain_vectors

        retain_vectors(indexes, fingerprint, [c["text"] for c in catalog.snapshot().chunks()])
    except Exception:
        for suffix in ("", "-journal", "-wal", "-shm"):
            remove_owned(indexes / ("vector-cache.sqlite3" + suffix), data_dir)


def recognize_rename(catalog, item, digest, archive=None):
    """Only a unique same-content missing path; existing copies stay independent."""
    connection = catalog._connection
    if item["base_revision"] or item["target_revision"] is not None:
        return item
    candidates = connection.execute(
        "SELECT d.doc_id,d.relative_path,d.current_revision,s.root_path,a.source_id AS archive_id FROM documents d JOIN sources s ON s.source_id=d.source_id JOIN document_versions v ON v.doc_id=d.doc_id AND v.revision=d.current_revision LEFT JOIN archive_sources a ON a.source_id=d.source_id WHERE v.content_sha256=? AND d.deleted=0 AND d.doc_id<>?",
        (digest, item["doc_id"]),
    ).fetchall()
    eligible = []
    for row in candidates:
        if (
            bool(row["archive_id"]) != bool(archive)
            or archive
            and row["archive_id"] != item["source_id"]
        ):
            continue
        try:
            old = checked_source(Path(row["root_path"]) / row["relative_path"])
        except ValueError:
            continue
        if archive:
            from kb_agent.ingestion.zip_source import open_archive

            with open_archive(
                archive["path"],
                settings=archive["settings"],
                version=archive["version"],
            ) as (_, members, _, _):
                missing = _path_key(row["relative_path"]) not in members
        else:
            try:
                old.stat()
                missing = False
            except FileNotFoundError:
                missing = True
            except OSError:
                missing = False
        if missing:
            eligible.append(row)
    if (
        len(eligible) != 1
        or connection.execute(
            "SELECT count(*) FROM import_items WHERE doc_id=?", (item["doc_id"],)
        ).fetchone()[0]
        != 1
    ):
        return item
    previous = eligible[0]
    with transaction(connection):
        connection.execute(
            "UPDATE import_items SET doc_id=?,base_revision=? WHERE job_id=? AND ordinal=?",
            (previous["doc_id"], previous["current_revision"], item["job_id"], item["ordinal"]),
        )
        connection.execute("DELETE FROM archive_members WHERE doc_id=?", (item["doc_id"],))
        connection.execute("DELETE FROM document_metadata WHERE doc_id=?", (item["doc_id"],))
        connection.execute("DELETE FROM documents WHERE doc_id=?", (item["doc_id"],))
        connection.execute(
            "UPDATE documents SET source_id=?,relative_path=?,path_key=? WHERE doc_id=?",
            (
                item["source_id"],
                item["relative_path"],
                _path_key(item["relative_path"]),
                previous["doc_id"],
            ),
        )
    return dict(item, doc_id=previous["doc_id"], base_revision=previous["current_revision"])


def duplicate_candidates(catalog, settings):
    docs = catalog.corpus_descriptor()["documents"]
    if len(docs) > 2000:
        raise StorageError("DUPLICATE_SCAN_LIMIT")
    signatures, results = [], []
    for doc in docs:
        checked_source(Path(doc["root_path"]) / doc["relative_path"])
        text = "".join(
            row[0]
            for row in catalog._connection.execute(
                "SELECT substr(text,1,100000) FROM positions WHERE doc_id=? AND revision=? ORDER BY ordinal LIMIT 100",
                (doc["doc_id"], doc["current_revision"]),
            )
        )[:100000]
        normalized = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text).casefold())
        shingles = set(
            heapq.nsmallest(
                128,
                {
                    hashlib.blake2b(normalized[n : n + 5].encode(), digest_size=8).hexdigest()
                    for n in range(max(1, len(normalized) - 4))
                },
            )
        )
        signature = (
            doc,
            hashlib.sha256(normalized.encode()).hexdigest(),
            shingles,
            len(normalized),
        )
        for other, digest, previous, length in signatures:
            exact = digest == signature[1]
            score = len(shingles & previous) / max(1, min(len(shingles), len(previous)))
            if (
                exact
                or min(length, len(normalized)) >= 50
                and min(length, len(normalized)) / max(length, len(normalized)) >= 0.7
                and score >= 0.75
            ):
                results.append(
                    dict(
                        left=other["doc_id"],
                        right=doc["doc_id"],
                        left_name=other["relative_path"],
                        right_name=doc["relative_path"],
                        kind="same_text_sample" if exact else "similar_text_sample",
                        similarity=round(score, 2),
                    )
                )
                if len(results) == 100:
                    return {"pairs": results, "limited": True}
        signatures.append(signature)
    return {"pairs": results, "limited": False}


def create_job(catalog, action, params):
    if action not in ACTIONS:
        raise StorageError("MAINTENANCE_REQUEST_INVALID")
    identifier = uuid4().hex
    with transaction(catalog._connection):
        catalog._connection.execute(
            "INSERT INTO maintenance_jobs(job_id,action,params_json,state,created_at) VALUES (?,?,?,'queued',?)",
            (identifier, action, json.dumps(params), time.time()),
        )
    return identifier


def job_state(catalog, identifier, *, state=None, phase=None, result=None, code=None):
    if state:
        with transaction(catalog._connection):
            catalog._connection.execute(
                "UPDATE maintenance_jobs SET state=?,phase=?,error_code=?,result_json=? WHERE job_id=?",
                (
                    state,
                    phase or state,
                    code,
                    json.dumps(result) if result is not None else None,
                    identifier,
                ),
            )
    row = catalog._connection.execute(
        "SELECT job_id,action,state,phase,error_code,result_json,params_json FROM maintenance_jobs WHERE job_id=?",
        (identifier,),
    ).fetchone()
    if row is None:
        raise StorageError("MAINTENANCE_NOT_FOUND")
    value = dict(row)
    raw_params = value.pop("params_json")
    if value["action"] == "delete":
        try:
            params = json.loads(raw_params)
            value["doc_ids"] = delete_ids(params)
            if params.get("client_action_id"):
                value["client_action_id"] = params["client_action_id"]
        except (ValueError, TypeError, StorageError):
            # Old/broken action parameters must not hide the other operation records.
            pass
    value["result"] = json.loads(value.pop("result_json") or "null")
    return value
