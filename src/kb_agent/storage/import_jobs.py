"""Durable checkpoints. Call mutations only while holding the data-directory lock."""

import json
import re
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from kb_agent.storage.catalog import _path_key, _relative_path
from kb_agent.storage.database import StorageError, checked_local_path, storage_errors, transaction

TERMINAL = {"succeeded", "completed_with_errors"}
ITEM_STATES = {"pending", "running", "succeeded", "skipped", "retryable_failed", "permanent_failed"}
STAGES = {"pending", "preflight", "parsing", "model_loading", "chunking", "publishing", "done"}
INDEX_STAGES = {"opening", "embedding", "keyword", "validating", "publishing", "ready"}


def eta_seconds(progress, now):
    """Seconds left in the embedding phase at its rate so far, or None (#1).

    Vectors from the cache cost almost nothing, so the rate counts computed chunks only, and
    the chunks still to come are assumed to miss the cache in the same share as so far.
    """
    if progress.get("phase") != "embedding":
        return None
    completed, reused = progress["completed"], progress["reused"]
    computed, elapsed = completed - reused, now - progress["phase_started_at"]
    if computed <= 0 or elapsed <= 0:
        return None
    left = (progress["total"] - completed) * computed / completed
    return round(left * elapsed / computed)


@contextmanager
def import_lock(data_dir, *, owner=False):
    """OS-owned lock, released on process death; no PID or stale-file guessing."""
    path = checked_local_path(
        checked_local_path(data_dir)
        / "storage"
        / ("library-owner.lock" if owner else "import.lock")
    )
    stream = None
    locked = False
    try:
        stream = path.open("a+b")
        if path.stat().st_size == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locked = True
        yield
    except OSError:
        raise StorageError("IMPORT_LOCK_FAILED" if locked else "IMPORT_BUSY") from None
    finally:
        if stream is not None:
            stream.close()  # Closing releases the OS lock, even after interruption.


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def _with_eta(progress):
    return dict(progress, eta_seconds=eta_seconds(progress, time.time()))


def _skips(value):
    """Counts only: a few fixed-vocabulary keys, each a bounded nonnegative integer."""
    if (
        type(value) is not dict
        or len(value) > 16
        or not all(
            type(key) is str
            and re.fullmatch(r"[a-z][a-z0-9_]{0,63}", key)
            and type(count) is int
            and 0 <= count <= 1_000_000
            for key, count in value.items()
        )
    ):
        raise StorageError("STORAGE_VALUE_INVALID")
    return value


class ImportJobs:
    def __init__(self, catalog):
        self.catalog, self.connection = catalog, catalog._connection

    def create_archive(self, path, names, spec, version):
        with transaction(self.connection):
            source = self.catalog.register_source(path)
            if (
                not self.connection.execute(
                    "SELECT 1 FROM archive_sources WHERE source_id=?", (source.source_id,)
                ).fetchone()
                and self.connection.execute(
                    "SELECT 1 FROM documents WHERE source_id=?", (source.source_id,)
                ).fetchone()
            ):
                raise StorageError("IMPORT_ARCHIVE_IDENTITY_CONFLICT")
            generation = uuid4().hex
            encoded = _json(version)
            self.connection.execute(
                "INSERT INTO archive_sources VALUES (?,?,?) ON CONFLICT(source_id) DO UPDATE SET generation=excluded.generation, version_json=excluded.version_json",
                (source.source_id, generation, encoded),
            )
            # Replace the current member set atomically without deleting originals
            # or history. Only verified selected members reactivate.
            self.connection.execute(
                "UPDATE archive_members SET active=0 WHERE doc_id IN (SELECT doc_id FROM documents WHERE source_id=?)",
                (source.source_id,),
            )
            job_id = self.create(path, names, spec, archive_source_id=source.source_id)
            self.connection.execute(
                "INSERT INTO archive_jobs VALUES (?,?,?,?,NULL)",
                (job_id, source.source_id, generation, encoded),
            )
            for item in self.items(job_id):
                self.connection.execute(
                    "INSERT INTO archive_members VALUES (?,0) ON CONFLICT(doc_id) DO UPDATE SET active=0",
                    (item["doc_id"],),
                )
            return job_id

    def archive(self, job_id):
        row = self.connection.execute(
            "SELECT a.*,s.root_path FROM archive_jobs a JOIN sources s ON s.source_id=a.source_id WHERE a.job_id=?",
            (job_id,),
        ).fetchone()
        if row is None:
            return None
        current = self.connection.execute(
            "SELECT generation FROM archive_sources WHERE source_id=?", (row["source_id"],)
        ).fetchone()
        if current is None or current[0] != row["generation"]:
            raise StorageError("IMPORT_ARCHIVE_CHANGED")
        return dict(
            path=row["root_path"],
            version=json.loads(row["version_json"]),
            payloads=json.loads(row["payloads_json"]) if row["payloads_json"] else None,
        )

    def freeze_payloads(self, job_id, payloads):
        with transaction(self.connection):
            archive = self.archive(job_id)
            if archive["payloads"] is not None and archive["payloads"] != payloads:
                raise StorageError("IMPORT_ARCHIVE_CHANGED")
            self.connection.execute(
                "UPDATE archive_jobs SET payloads_json=? WHERE job_id=?", (_json(payloads), job_id)
            )

    def _check_archive_generation(self, job_id):
        row = self.connection.execute(
            "SELECT j.generation=a.generation FROM archive_jobs j JOIN archive_sources a ON a.source_id=j.source_id WHERE j.job_id=?",
            (job_id,),
        ).fetchone()
        if row is not None and not row[0]:
            raise StorageError("IMPORT_ARCHIVE_CHANGED")

    def activate_archive_member(self, item):
        with transaction(self.connection):
            self.current(item)
            self.connection.execute(
                "UPDATE archive_members SET active=1 WHERE doc_id=?", (item["doc_id"],)
            )

    def create(self, root, relative_paths, spec, *, archive_source_id=None):
        if not isinstance(relative_paths, (list, tuple)) or not 1 <= len(relative_paths) <= 1000:
            raise StorageError("IMPORT_REQUEST_INVALID")
        paths = [_relative_path(p) for p in relative_paths]
        encoded = _json(spec)
        if len(encoded.encode("utf-8")) > 32768:
            raise StorageError("IMPORT_REQUEST_INVALID")
        job_id = uuid4().hex
        with transaction(self.connection):
            source = self.catalog.register_source(root)
            known = self.catalog.documents_by_path()
            documents = []
            for path in paths:
                matches = known.get(_path_key(str(Path(source.root_path) / path)), [])
                if len(matches) > 1:
                    raise StorageError("IMPORT_DOCUMENT_AMBIGUOUS")
                document = (
                    self.catalog.document(matches[0]["doc_id"])
                    if matches
                    else self.catalog.register_document(source.source_id, path)
                )
                if document.deleted:
                    raise StorageError("DOCUMENT_DELETED")
                is_archive = (
                    self.connection.execute(
                        "SELECT 1 FROM archive_sources WHERE source_id=?", (document.source_id,)
                    ).fetchone()
                    is not None
                )
                if (archive_source_id is None and is_archive) or (
                    archive_source_id is not None and document.source_id != archive_source_id
                ):
                    raise StorageError("IMPORT_ARCHIVE_IDENTITY_CONFLICT")
                documents.append(document)
            if len({d.doc_id for d in documents}) != len(documents):
                raise StorageError("IMPORT_REQUEST_INVALID")
            self.connection.execute(
                "INSERT INTO import_jobs (job_id, spec_json, state) VALUES (?, ?, 'queued')",
                (job_id, encoded),
            )
            for ordinal, doc in enumerate(documents, 1):
                original = self.catalog.source(doc.source_id)
                self.connection.execute(
                    "INSERT INTO import_items (job_id, ordinal, doc_id, source_id, root_path, relative_path, base_revision, state, stage) VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', 'pending')",
                    (
                        job_id,
                        ordinal,
                        doc.doc_id,
                        original.source_id,
                        original.root_path,
                        doc.relative_path,
                        doc.current_revision,
                    ),
                )
        return job_id

    @storage_errors
    def job(self, job_id):
        if type(job_id) is not str or not re.fullmatch(r"[0-9a-f]{32}", job_id):
            raise StorageError("IMPORT_REQUEST_INVALID")
        row = self.connection.execute(
            "SELECT * FROM import_jobs WHERE job_id=?", (job_id,)
        ).fetchone()
        if row is None:
            raise StorageError("IMPORT_NOT_FOUND")
        return dict(row)

    @storage_errors
    def items(self, job_id):
        self.job(job_id)
        return [
            dict(row)
            for row in self.connection.execute(
                "SELECT * FROM import_items WHERE job_id=? ORDER BY ordinal", (job_id,)
            )
        ]

    def status(self, job_id):
        with transaction(self.connection, write=False):
            job, items = self.job(job_id), self.items(job_id)
            counts = Counter(item["state"] for item in items)
            # A reused or retried file reads the counts stored with the version it ended on;
            # None means unknown (not saved, or saved before the counts were kept).
            stored = {
                (row["doc_id"], row["revision"]): json.loads(row["counts_json"])
                for row in self.connection.execute(
                    "SELECT DISTINCT s.doc_id, s.revision, s.counts_json FROM version_skips s "
                    "JOIN import_items i ON i.doc_id=s.doc_id AND i.target_revision=s.revision "
                    "WHERE i.job_id=?",
                    (job_id,),
                )
            }
            views = [
                {
                    **{k: row[k] for k in ("ordinal", "state", "stage", "attempts", "error_code")},
                    "skipped": stored.get((row["doc_id"], row["target_revision"]))
                    if row["state"] == "succeeded"
                    else None,
                }
                for row in items
            ]
            return {
                "job_id": job_id,
                "state": job["state"],
                "attempts": job["attempts"],
                "error_code": job["error_code"],
                "corpus_id": job["corpus_id"],
                "progress": _with_eta(json.loads(job["progress_json"]))
                if job["progress_json"]
                else None,
                "coverage": json.loads(job["coverage_json"]) if job["coverage_json"] else None,
                "elapsed_seconds": max(
                    0, int((job["finished_at"] or time.time()) - job["started_at"])
                )
                if job["started_at"] is not None
                else None,
                "total": len(items),
                "counts": {state: counts[state] for state in sorted(ITEM_STATES)},
                # Saved files that are missing some content; ordinary files count zero.
                "partial": sum(any((view["skipped"] or {}).values()) for view in views),
                "items": views,
            }

    def _owner(self, job_id, token):
        job = self.job(job_id)
        if job["run_token"] != token or job["state"] not in {"running", "indexing"}:
            raise StorageError("IMPORT_ATTEMPT_CONFLICT")

    def claim(self, job_id, spec):
        with transaction(self.connection):
            job = self.job(job_id)
            if job["spec_json"] != _json(spec):
                raise StorageError("IMPORT_CONFIG_MISMATCH")
            if job["state"] in TERMINAL:
                return None
            token = uuid4().hex
            self.connection.execute(
                "UPDATE import_jobs SET state='running', run_token=?, attempts=attempts+1, error_code=NULL, corpus_id=NULL, progress_json=NULL, started_at=?, finished_at=NULL WHERE job_id=?",
                (token, time.time(), job_id),
            )
            # A previous running item can only be reclaimed after the OS lock.
            self.connection.execute(
                "UPDATE import_items SET state='pending', stage='pending', error_code=NULL WHERE job_id=? AND state IN ('running', 'retryable_failed')",
                (job_id,),
            )
            return token

    def current(self, item):
        self._check_archive_generation(item["job_id"])
        doc = self.catalog.document(item["doc_id"])
        source = self.catalog.source(doc.source_id)
        revision = (
            item["target_revision"]
            if item["target_revision"] is not None
            else item["base_revision"]
        )
        if (doc.source_id, source.root_path, doc.relative_path, doc.current_revision) != (
            item["source_id"],
            item["root_path"],
            item["relative_path"],
            revision,
        ):
            raise StorageError("IMPORT_DOCUMENT_CHANGED")
        if doc.deleted:
            raise StorageError("DOCUMENT_DELETED")
        return doc

    def step(self, job_id, token, ordinal, stage, *, state="running", code=None):
        if (
            stage not in STAGES
            or state not in ITEM_STATES
            or (code is not None and not re.fullmatch(r"[A-Z][A-Z0-9_]{0,63}", code))
        ):
            raise StorageError("IMPORT_REQUEST_INVALID")
        with transaction(self.connection):
            self._owner(job_id, token)
            changed = self.connection.execute(
                "UPDATE import_items SET stage=?, state=?, error_code=?, attempts=attempts+? WHERE job_id=? AND ordinal=?",
                (stage, state, code, int(stage == "preflight"), job_id, ordinal),
            ).rowcount
            if changed != 1:
                raise StorageError("IMPORT_REQUEST_INVALID")

    def reserve(self, job_id, token, item, digest, spec):
        with transaction(self.connection):
            self._owner(job_id, token)
            doc = self.current(item)
            if item["target_revision"] is not None:
                if item["content_sha256"] == digest:
                    return item
                if self.is_published(item):
                    raise StorageError("IMPORT_DOCUMENT_CHANGED")
            doc = self.catalog.record_version(
                doc.doc_id,
                digest,
                expected_revision=doc.current_revision,
                parser_version=spec["parser_version"],
                chunker_version=spec["embedding"]["chunking"],
                embedding_version=spec["embedding"]["sha256"],
            )
            self.connection.execute(
                "UPDATE import_items SET target_revision=?, content_sha256=? WHERE job_id=? AND ordinal=?",
                (doc.current_revision, digest, job_id, item["ordinal"]),
            )
            return {**item, "target_revision": doc.current_revision, "content_sha256": digest}

    def compatible(self, job_id, spec):
        self.job(job_id)
        rows = self.catalog.corpus_descriptor()["documents"]
        if any(
            (row["chunker_version"], row["embedding_version"])
            != (spec["embedding"]["chunking"], spec["embedding"]["sha256"])
            for row in rows
        ):
            raise StorageError("IMPORT_MODEL_MISMATCH")

    def fail_item(self, job_id, token, item, state, code):
        with transaction(self.connection):
            self._owner(job_id, token)
            try:
                doc = self.current(item)
            except StorageError as exc:
                if exc.code not in {"IMPORT_DOCUMENT_CHANGED", "DOCUMENT_DELETED"}:
                    raise
            else:
                self.catalog.set_processing_state(
                    doc.doc_id, state, expected_revision=doc.current_revision, error_code=code
                )
            self.connection.execute(
                "UPDATE import_items SET state=?, error_code=? WHERE job_id=? AND ordinal=?",
                (state, code, job_id, item["ordinal"]),
            )

    def is_published(self, item):
        doc = self.current(item)
        return (
            doc.processing_state == "succeeded"
            and self.connection.execute(
                "SELECT 1 FROM version_contents WHERE doc_id=? AND revision=?",
                (doc.doc_id, doc.current_revision),
            ).fetchone()
            is not None
        )

    def publish(self, job_id, token, item, records, chunks, skipped=None):
        with transaction(self.connection):
            self._owner(job_id, token)
            self.current(item)
            self.catalog.publish_content(
                item["doc_id"],
                expected_revision=item["target_revision"],
                records=records,
                chunks=chunks,
            )
            if skipped is not None:
                # Replace, never add: a retry re-parses the same version and counts it again.
                self.connection.execute(
                    "INSERT INTO version_skips VALUES (?, ?, ?) ON CONFLICT(doc_id, revision) "
                    "DO UPDATE SET counts_json=excluded.counts_json",
                    (item["doc_id"], item["target_revision"], _json(_skips(skipped))),
                )
            self.step(job_id, token, item["ordinal"], "done", state="succeeded")
            self.activate_archive_member(item)

    def indexing(self, job_id, token):
        with transaction(self.connection):
            self._owner(job_id, token)
            self.connection.execute(
                "UPDATE import_jobs SET state='indexing' WHERE job_id=?", (job_id,)
            )

    def index_progress(self, job_id, token, phase, completed, total, reused, item_seconds=None):
        """Index phase counts, with the seconds each finished phase and item stage took (#1).

        ``item_seconds`` sums, over this run's files, the time spent in each item stage
        (parsing, chunking, publishing...); the latest value given is kept.
        """
        if (
            phase not in INDEX_STAGES
            or any(type(n) is not int or n < 0 for n in (completed, total, reused))
            or not reused <= completed <= total
            or item_seconds is not None
            and not all(
                stage in STAGES and type(seconds) in (int, float) and seconds >= 0
                for stage, seconds in item_seconds.items()
            )
        ):
            raise StorageError("IMPORT_REQUEST_INVALID")
        with transaction(self.connection):
            self._owner(job_id, token)
            job = self.job(job_id)
            previous = json.loads(job["progress_json"]) if job["progress_json"] else {}
            now = time.time()
            same = previous.get("phase") == phase
            phase_seconds = dict(previous.get("phase_seconds", {}))
            if previous and not same:
                # A finished phase keeps its duration; the running one counts from its start.
                phase_seconds[previous["phase"]] = round(
                    phase_seconds.get(previous["phase"], 0) + now - previous["phase_started_at"], 3
                )
            value = dict(
                phase=phase,
                completed=completed,
                total=total,
                reused=reused,
                phase_started_at=previous.get("phase_started_at", now) if same else now,
                phase_seconds=phase_seconds,
                item_seconds={k: round(v, 3) for k, v in item_seconds.items()}
                if item_seconds is not None
                else previous.get("item_seconds", {}),
            )
            self.connection.execute(
                "UPDATE import_jobs SET progress_json=? WHERE job_id=?", (_json(value), job_id)
            )

    def stopped(self, job_id, code="IMPORT_CANCELLED"):
        """Call after the ordinary import call returns, with the import lock held."""
        if not re.fullmatch(r"[A-Z][A-Z0-9_]{0,63}", code):
            raise StorageError("IMPORT_REQUEST_INVALID")
        with transaction(self.connection):
            if self.job(job_id)["state"] in TERMINAL:
                return  # A concurrent natural completion wins over cancellation.
            self.connection.execute(
                "UPDATE import_jobs SET state='retryable_failed', error_code=?, run_token=NULL, finished_at=? WHERE job_id=?",
                (code, time.time(), job_id),
            )
            self.connection.execute(
                "UPDATE import_items SET state='retryable_failed', error_code=? WHERE job_id=? AND state='running'",
                (code, job_id),
            )

    def finish(self, job_id, token, *, corpus_id=None, code=None):
        with transaction(self.connection):
            self._owner(job_id, token)
            states = {i["state"] for i in self.items(job_id)}
            state = (
                "retryable_failed"
                if code or states & {"pending", "running", "retryable_failed"}
                else "completed_with_errors"
                if states - {"succeeded"}
                else "succeeded"
            )
            self.connection.execute(
                "UPDATE import_jobs SET state=?, corpus_id=?, error_code=?, run_token=NULL, finished_at=? WHERE job_id=?",
                (state, corpus_id, code, time.time(), job_id),
            )
