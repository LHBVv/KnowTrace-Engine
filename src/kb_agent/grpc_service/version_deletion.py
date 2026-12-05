"""Durable fences for the gRPC import queue's immutable caller versions.

The queue owns one configured workspace/KB and serializes admissions. A pending
fence and its mutation key commit together *before* touching either index. A
crash can therefore require cleanup again but cannot admit another import.
"""

import os
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from uuid import uuid4

from kb_agent.grpc_service.errors import EngineFailure
from kb_agent.storage.database import StorageError, checked_local_path
from kb_agent.storage.import_jobs import ImportJobs


class VersionDeletions:
    def __init__(self, root):
        self.path = root / "deletions.sqlite3"
        self.marker = root / "deletions.required"
        self._identity = None

    @contextmanager
    def database(self, request_id="", *, create=False):
        try:
            path = checked_local_path(self.path).as_uri()
            mode = "rwc" if create else "rw"
            with closing(sqlite3.connect(f"{path}?mode={mode}", uri=True)) as db, db:
                if self._identity is not None:
                    current = db.execute("SELECT id FROM identity").fetchone()
                    if current != (self._identity,):
                        raise EngineFailure("ENGINE_NOT_READY", request_id)
                yield db
        except (sqlite3.Error, StorageError):
            raise EngineFailure("ENGINE_NOT_READY", request_id) from None

    def initialize(self, queue):
        marker = checked_local_path(self.marker)
        identity = marker.read_text(encoding="ascii") if marker.exists() else None
        with self.database(create=identity is None) as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS scope(workspace TEXT, kb TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS identity(id TEXT NOT NULL)")
            db.execute(
                "CREATE TABLE IF NOT EXISTS versions("
                "document TEXT, version TEXT, sha TEXT NOT NULL, done INTEGER NOT NULL, "
                "PRIMARY KEY(document, version))"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS requests("
                "id TEXT PRIMARY KEY, document TEXT, version TEXT, sha TEXT)"
            )
            scope = (queue.workspace_id, queue.knowledge_base_id)
            saved = db.execute("SELECT workspace, kb FROM scope").fetchone()
            identifier = db.execute("SELECT id FROM identity").fetchone()
            if saved is not None and saved != scope:
                raise EngineFailure("ENGINE_NOT_READY")
            if identity is not None:
                if saved != scope or identifier != (identity,):
                    raise EngineFailure("ENGINE_NOT_READY")
                self._identity = identity
                return
            # Older job JSON did not name its workspace or KB. A complete
            # match of its workspace-derived keys *and* KB-derived version
            # paths establishes ownership before binding this directory.
            if saved is None:
                queue.verify_legacy_scope()
                db.execute("INSERT INTO scope VALUES (?, ?)", scope)
            if identifier is None:
                identifier = (uuid4().hex,)
                db.execute("INSERT INTO identity VALUES (?)", identifier)
        # The sidecar distinguishes a pre-feature directory from a lost fence
        # database. Write it before admitting RPCs; a partial sidecar fails
        # closed. After a crash between commits the intact DB keeps its identity.
        with marker.open("x", encoding="ascii") as stream:
            stream.write(identifier[0])
            stream.flush()
            os.fsync(stream.fileno())
        self._identity = identifier[0]

    def check_import_key(self, request_id):
        with self.database(request_id) as db:
            if db.execute("SELECT 1 FROM requests WHERE id=?", (request_id,)).fetchone():
                raise EngineFailure("REQUEST_ID_CONFLICT", request_id)

    def check_import_versions(self, entries, request_id):
        with self.database(request_id) as db:
            for document, version, sha in entries:
                row = db.execute(
                    "SELECT sha FROM versions WHERE document=? AND version=?", (document, version)
                ).fetchone()
                if row is not None:
                    code = (
                        "DOCUMENT_VERSION_DELETED" if row[0] == sha else "IMPORT_VERSION_CONFLICT"
                    )
                    raise EngineFailure(code, request_id)

    def fenced(self, files, request_id=""):
        with self.database(request_id) as db:
            return any(
                db.execute(
                    "SELECT 1 FROM versions WHERE document=? AND version=?",
                    (entry["document_id"], entry["version"]),
                ).fetchone()
                for entry in files
            )

    def delete(self, queue, request):
        target = (request.document_id, request.version, request.content_sha256)
        request_id = request.request_id
        with self.database(request_id) as db:
            db.execute("BEGIN IMMEDIATE")
            saved = db.execute(
                "SELECT document, version, sha FROM requests WHERE id=?", (request_id,)
            ).fetchone()
            if saved is not None and saved != target:
                raise EngineFailure("REQUEST_ID_CONFLICT", request_id)
            receipt = db.execute(
                "SELECT sha, done FROM versions WHERE document=? AND version=?", target[:2]
            ).fetchone()
            if saved is not None and receipt == (target[2], 1):
                return  # Exact durable replay, including after a lost response.
            jobs = queue._all()
            if any(
                request_id == job["submit_request_id"]
                or request_id in job["stop_requests"]
                or request_id in job["resume_requests"]
                for job in jobs
            ):
                raise EngineFailure("REQUEST_ID_CONFLICT", request_id)
            known = queue.registered_digest(*target[:2])
            if (known is not None and known != target[2]) or (receipt and receipt[0] != target[2]):
                raise EngineFailure("IMPORT_VERSION_CONFLICT", request_id)
            # A process can stop between the old queue's atomic job write
            # and its separate version/key writes. The job's immutable file
            # entries still bind that version, including an unparsed file.
            owners = [
                (job, entry)
                for job in jobs
                for entry in job["files"]
                if (entry["document_id"], entry["version"]) == target[:2]
            ]
            if any(entry["content_sha256"] != target[2] for _, entry in owners):
                raise EngineFailure("IMPORT_VERSION_CONFLICT", request_id)
            if known is not None and not owners:
                raise EngineFailure("ENGINE_NOT_READY", request_id)
            if saved is None:
                db.execute("INSERT INTO requests VALUES (?, ?, ?, ?)", (request_id, *target))
            if receipt and receipt[1]:
                return
            # Another version being imported could become a shared owner of
            # this exact catalog revision while we collect retained revisions.
            if any(job["phase"] == "running" for job in jobs) or any(
                job["phase"] == "queued" for job, _ in owners
            ):
                # Preserve the retry's identity without fencing out the active
                # import: it retains the right to publish and finish.
                db.commit()
                raise EngineFailure("ENGINE_BUSY", request_id)
            db.execute("INSERT OR IGNORE INTO versions VALUES (?, ?, ?, 0)", target)
            fenced = set(db.execute("SELECT document, version FROM versions"))

        # The durable marker survives failures from either the catalog or the
        # index backend. Historical import_items survive content cleanup.
        def resolve(catalog):
            return self._revisions(catalog, queue, jobs, target, fenced, request_id)

        queue.library.remove_import_revisions(resolve)
        with self.database(request_id) as db:
            db.execute("UPDATE versions SET done=1 WHERE document=? AND version=?", target[:2])

    @staticmethod
    def _revisions(catalog, queue, jobs, target, fenced, request_id):
        targets, retained = set(), set()
        related_docs, identified = set(), set()
        imports = ImportJobs(catalog)
        for job in jobs:
            if job["library_job"] is None:
                continue
            files = [entry for entry in job["files"] if entry["error"] is None]
            items = imports.items(job["library_job"])
            for entry, item in zip(files, items, strict=True):
                owner = entry["document_id"], entry["version"]
                if owner[0] == target[0]:
                    related_docs.add(item["doc_id"])
                if item["target_revision"] is None:
                    continue  # Never reserved a catalog version.
                if item["content_sha256"] != entry["content_sha256"]:
                    raise EngineFailure("ENGINE_NOT_READY", request_id)
                revision = item["doc_id"], item["target_revision"]
                identified.add(revision)
                if owner == target[:2]:
                    if entry["content_sha256"] != target[2]:
                        raise EngineFailure("IMPORT_VERSION_CONFLICT", request_id)
                    targets.add(revision)
                elif owner not in fenced:
                    retained.add(revision)
        # A maintenance migration can seal a fresh revision without an import
        # job. Its digest alone does not prove which caller versions own it.
        # Check inside the same library/OS lock as cleanup, including on retry.
        directory = queue.file_directory(target[0])
        for doc in catalog.corpus_descriptor()["documents"]:
            revision = doc["doc_id"], doc["current_revision"]
            if revision in identified:
                continue
            owned_path = (
                Path(doc["root_path"]) == queue.root / "files"
                and Path(doc["relative_path"]).parts[0] == directory
            )
            if doc["doc_id"] in related_docs or owned_path:
                current = catalog._connection.execute(
                    "SELECT content_sha256 FROM document_versions WHERE doc_id=? AND revision=?",
                    revision,
                ).fetchone()
                if current[0] == target[2]:
                    raise EngineFailure("ENGINE_NOT_READY", request_id)
        return targets, retained
