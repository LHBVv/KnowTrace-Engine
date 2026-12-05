"""SubmitImport, GetImport, StopImport and ResumeImport over the library's import jobs (#22).

The contract's job is a durable, queued thing with its own identity; the library's import job
runs one set of files once. ``ImportQueue`` is the part between them. Each accepted submission
is a small JSON record under ``<data_dir>/grpc-imports``, with its files staged next to it, so
a lost acknowledgement can be retried and a restart finds the queue as it was. One worker takes
jobs in order, creates the library job at that moment, and lets ``LibraryService`` run it: the
file checks, stop handling and the retrieval pause are the ones the local API already uses.
"""

import hashlib
import json
import os
import re
import shutil
import threading
import time
from pathlib import Path, PurePosixPath
from uuid import uuid4

from google.protobuf import timestamp_pb2

from kb_agent.grpc_service.errors import EngineFailure, import_code
from kb_agent.grpc_service.version_deletion import VersionDeletions
from kb_agent.storage.catalog import Catalog
from kb_agent.storage.database import StorageError, checked_local_path
from kb_agent.storage.import_jobs import TERMINAL, ImportJobs, import_lock
from knowtrace.engine.v1 import engine_pb2

MAX_REQUEST_BYTES = 4 * 1024 * 1024
MAX_DOCUMENTS = 1000
MAX_FILE_BYTES = 200 * 1024 * 1024
SHA256 = re.compile(r"[0-9a-f]{64}")
IDENTIFIER = re.compile(r"[^\x00-\x1f]{1,256}")
RESERVED = re.compile(r"^(con|prn|aux|nul|com[1-9]|lpt[1-9])(\..*)?$", re.IGNORECASE)
OOXML = "application/vnd.openxmlformats-officedocument."
MEDIA_TYPES = {
    ".pdf": {"application/pdf"},
    ".docx": {OOXML + "wordprocessingml.document"},
    ".pptx": {OOXML + "presentationml.presentation"},
    ".xlsx": {OOXML + "spreadsheetml.sheet"},
    ".txt": {"text/plain"},
    ".md": {"text/markdown", "text/plain"},
}
# A resume cannot repair these (see ImportJob in the contract).
NOT_RESUMABLE = {"IMPORT_CONFIG_MISMATCH"}
STATES = {
    "queued": engine_pb2.IMPORT_STATE_QUEUED,
    "running": engine_pb2.IMPORT_STATE_RUNNING,
    "indexing": engine_pb2.IMPORT_STATE_INDEXING,
    "succeeded": engine_pb2.IMPORT_STATE_SUCCEEDED,
    "completed_with_errors": engine_pb2.IMPORT_STATE_COMPLETED_WITH_ERRORS,
    "retryable_failed": engine_pb2.IMPORT_STATE_RETRYABLE_FAILED,
}
FILE_STATES = {
    "pending": engine_pb2.IMPORT_FILE_STATE_PENDING,
    "running": engine_pb2.IMPORT_FILE_STATE_RUNNING,
    "succeeded": engine_pb2.IMPORT_FILE_STATE_SUCCEEDED,
    "skipped": engine_pb2.IMPORT_FILE_STATE_SKIPPED,
    "retryable_failed": engine_pb2.IMPORT_FILE_STATE_RETRYABLE_FAILED,
    "permanent_failed": engine_pb2.IMPORT_FILE_STATE_PERMANENT_FAILED,
}


def _digest(*parts):
    return hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()


def _write(path, value):
    """Atomically: a reader, or a restart, sees the old record or the new one."""
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    writer = temporary.open("x", encoding="utf-8")
    try:
        with writer as stream:
            json.dump(value, stream, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _timestamp(seconds):
    value = timestamp_pb2.Timestamp()
    value.FromNanoseconds(int(seconds * 1e9))
    return value


def safe_filename(name):
    """A plain file name, or None: no directory, no control character, no reserved name."""
    if (
        not name
        or len(name) > 255
        or name != PurePosixPath(name).name
        or any(char in '<>:"/\\|?*' for char in name)
        or name.endswith((" ", "."))
        or any(ord(char) < 32 for char in name)
        or RESERVED.match(name)
    ):
        return None
    return name


def _format_ok(document):
    allowed = MEDIA_TYPES.get(PurePosixPath(document.filename).suffix.lower())
    return allowed is not None and document.media_type.split(";")[0].strip().lower() in allowed


class ImportQueue:
    def __init__(self, settings, library, *, poll_seconds=0.2):
        self.settings, self.library = settings, library
        self.workspace_id = settings.grpc_workspace_id
        self.knowledge_base_id = settings.grpc_knowledge_base_id
        self.root = checked_local_path(settings.data_dir / "grpc-imports")
        self.deletions = VersionDeletions(self.root)
        self.poll_seconds = poll_seconds
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._closing = threading.Event()
        self._started = threading.Event()
        self._working = threading.Event()
        self._thread = None
        self._mutations = {}
        self._version_digests = {}

    @property
    def _jobs(self):
        return self.root / "jobs"

    def _job_path(self, job_id):
        return self._jobs / f"{job_id}.json"

    def start(self):
        # Library initialization takes the cross-process owner lease. Without
        # it two independent queue locks could race an admission and a fence.
        self.library._available()
        for name in ("jobs", "keys", "versions", "staged", "files", "documents", "uploads"):
            checked_local_path(self.root / name).mkdir(parents=True, exist_ok=True)
        self.deletions.initialize(self)
        self._restore_admissions()
        self._recover()
        self._thread = threading.Thread(target=self._loop, name="engine-imports", daemon=True)
        self._thread.start()
        self._started.set()

    @property
    def ready(self):
        return self._started.is_set() and not self._closing.is_set()

    def close(self):
        self._closing.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def busy(self):
        return self._working.is_set() or self.library.busy

    # Reading and writing the ledger.

    def load(self, job_id, request_id=""):
        if not re.fullmatch(r"[0-9a-f]{32}", job_id):
            raise EngineFailure("IMPORT_NOT_FOUND", request_id)
        try:
            with self._lock:  # Windows refuses to replace a file a reader holds open.
                return _read(self._job_path(job_id))
        except FileNotFoundError:
            raise EngineFailure("IMPORT_NOT_FOUND", request_id) from None

    def _save(self, job):
        job["updated_at"] = time.time()
        with self._lock:
            _write(self._job_path(job["job_id"]), job)
            self._bind_job(job)

    def _bind_job(self, job):
        """The atomic job record owns its keys even if a derived index write was interrupted."""
        bindings = [(job["submit_request_id"], job.get("submit_method", "SubmitImport"))]
        bindings.extend((key, "StopImport") for key in job["stop_requests"])
        bindings.extend((key, "ResumeImport") for key in job["resume_requests"])
        for key, method in bindings:
            binding = (method, job["job_id"])
            if self._mutations.setdefault(key, binding) != binding:
                # Older queues permitted ambiguous control keys. Keep both jobs readable,
                # but no caller can safely replay this particular key.
                self._mutations[key] = ("", "")
        for entry in job["files"]:
            version = (entry["document_id"], entry["version"])
            digest = entry["content_sha256"]
            if self._version_digests.setdefault(version, digest) != digest:
                raise EngineFailure("ENGINE_NOT_READY")

    def _existing_mutation(self, request_id, method, job_id=None):
        self.deletions.check_import_key(request_id)
        binding = self._mutations.get(request_id)
        if binding is None:
            return None
        if binding[0] != method or (job_id is not None and binding[1] != job_id):
            raise EngineFailure("REQUEST_ID_CONFLICT", request_id)
        return self.load(binding[1], request_id)

    def _restore_admissions(self):
        """Rebuild derived indexes only after the owner lease and durable scope are verified."""
        jobs = self._all()
        for job in jobs:
            if (
                job.get("workspace_id", self.workspace_id),
                job.get("knowledge_base_id", self.knowledge_base_id),
            ) != (self.workspace_id, self.knowledge_base_id):
                raise EngineFailure("ENGINE_NOT_READY")
            self._bind_job(job)
            self._index_submission(job)
        self.verify_legacy_scope(jobs)
        for directory, width in (("jobs", 32), ("keys", 64), ("versions", 64), ("documents", 32)):
            pattern = re.compile(rf"[0-9a-f]{{{width}}}\.json\.[0-9a-f]{{32}}\.tmp")
            for path in (self.root / directory).glob("*.tmp"):
                if pattern.fullmatch(path.name):
                    checked_local_path(path).unlink()
        for path in (self.root / "uploads").glob("import-*.part"):
            checked_local_path(path).unlink()
        known = {job["job_id"] for job in jobs}
        for directory in (self.root / "staged").iterdir():
            if directory.name in known or not re.fullmatch(r"[a-f0-9]{32}", directory.name):
                continue
            parts = list(checked_local_path(directory).iterdir())
            if all(part.name.isdecimal() and checked_local_path(part).is_file() for part in parts):
                for part in parts:
                    part.unlink()
                directory.rmdir()

    def _index_submission(self, job):
        def ensure(path, value):
            if not path.exists():
                _write(path, value)
            elif _read(path) != value:
                raise EngineFailure("ENGINE_NOT_READY", job["submit_request_id"])

        try:
            for entry in job["files"]:
                ensure(
                    self._version_record(entry["document_id"], entry["version"]),
                    {"content_sha256": entry["content_sha256"]},
                )
            key = _digest(self.workspace_id, job["submit_request_id"])
            ensure(self.root / "keys" / f"{key}.json", {"job_id": job["job_id"]})
        except (OSError, ValueError):
            raise EngineFailure("ENGINE_NOT_READY", job["submit_request_id"]) from None

    def _all(self):
        with self._lock:
            jobs = [_read(path) for path in self._jobs.glob("*.json")]
        return sorted(jobs, key=lambda job: (job["sequence"], job["job_id"]))

    def documents(self, *, live=False, frozen_sources=()):
        """Read caller IDs from a live library or an archived mapping-only receipt."""
        with self._lock:
            mapping = {}
            for path in (self.root / "documents").glob("*.json"):
                record = _read(path)
                caller = record.get("document_id") if isinstance(record, dict) else None
                if not isinstance(caller, str) or not IDENTIFIER.fullmatch(caller):
                    raise ValueError("Invalid import document mapping")
                mapping[path.stem] = caller
            # Catalog publication precedes the mapping write. A failed write must
            # never make a platform-owned file appear under its internal engine ID.
            files = self.root / "files"
            if live:
                with Catalog(self.settings.data_dir) as catalog:
                    descriptor = catalog.corpus_descriptor()
                docs = descriptor["documents"]
                if not isinstance(docs, list):
                    raise ValueError("Invalid corpus descriptor")
                locations = (
                    (doc["doc_id"], Path(doc["relative_path"]))
                    for doc in docs
                    if Path(doc["root_path"]) == files
                )
            else:
                # GetRun also serves sources that have since left the live index.
                locations = (
                    (source["source_id"], path.relative_to(files))
                    for source in frozen_sources
                    if (path := Path(source.get("source_path") or "")).is_relative_to(files)
                )
            for internal, relative in locations:
                caller = mapping.get(internal)
                if (
                    not relative.parts
                    or caller is None
                    or self.file_directory(caller) != relative.parts[0]
                ):
                    raise ValueError("Unpublished import document mapping")
            return mapping

    # Submit.

    def _check(self, request):
        request_id = request.request_id
        if request.ByteSize() > MAX_REQUEST_BYTES:
            raise EngineFailure("IMPORT_REQUEST_TOO_LARGE", request_id)
        if not 1 <= len(request.documents) <= MAX_DOCUMENTS:
            raise EngineFailure("IMPORT_REQUEST_INVALID", request_id)
        seen = set()
        for document in request.documents:
            key = document.document_id, document.version
            if (
                not IDENTIFIER.fullmatch(document.document_id)
                or not IDENTIFIER.fullmatch(document.version)
                or key in seen
                or safe_filename(document.filename) is None
                or not SHA256.fullmatch(document.content_sha256)
                or document.WhichOneof("input") is None
            ):
                raise EngineFailure("IMPORT_REQUEST_INVALID", request_id)
            seen.add(key)

    def _version_record(self, document_id, version):
        name = _digest(self.workspace_id, self.knowledge_base_id, document_id, version)
        return self.root / "versions" / f"{name}.json"

    @staticmethod
    def file_directory(document_id):
        return _digest(document_id)[:32]

    def registered_digest(self, document_id, version):
        path = self._version_record(document_id, version)
        digest = self._version_digests.get((document_id, version))
        if path.exists():
            indexed = _read(path)["content_sha256"]
            if digest is not None and indexed != digest:
                raise EngineFailure("ENGINE_NOT_READY")
            return indexed
        return digest

    def verify_legacy_scope(self, jobs=None):
        keys, versions = set(), set()
        for job in self._all() if jobs is None else jobs:
            key = (
                self.root / "keys" / f"{_digest(self.workspace_id, job['submit_request_id'])}.json"
            )
            if not key.exists() or _read(key)["job_id"] != job["job_id"]:
                raise EngineFailure("ENGINE_NOT_READY")
            keys.add(key)
            for entry in job["files"]:
                path = self._version_record(entry["document_id"], entry["version"])
                if not path.exists() or _read(path)["content_sha256"] != entry["content_sha256"]:
                    raise EngineFailure("ENGINE_NOT_READY")
                versions.add(path)
        if keys != set((self.root / "keys").glob("*.json")) or versions != set(
            (self.root / "versions").glob("*.json")
        ):
            raise EngineFailure("ENGINE_NOT_READY")
        if not keys and any((self.root / "documents").glob("*.json")):
            raise EngineFailure("ENGINE_NOT_READY")

    def delete_version(self, request):
        request_id = request.request_id
        if request.workspace_id != self.workspace_id:
            raise EngineFailure("WORKSPACE_NOT_FOUND", request_id)
        if request.knowledge_base_id != self.knowledge_base_id:
            raise EngineFailure("KNOWLEDGE_BASE_NOT_FOUND", request_id)
        if (
            not IDENTIFIER.fullmatch(request.document_id)
            or not IDENTIFIER.fullmatch(request.version)
            or not SHA256.fullmatch(request.content_sha256)
        ):
            raise EngineFailure("IMPORT_REQUEST_INVALID", request_id)
        with self._lock:
            try:
                self.deletions.delete(self, request)
            except EngineFailure:
                raise
            except Exception as exc:
                code = getattr(exc, "code", None)
                if code in {"IMPORT_BUSY", "QA_BUSY", "ENGINE_BUSY"}:
                    raise EngineFailure("ENGINE_BUSY", request_id) from None
                raise EngineFailure("ENGINE_NOT_READY", request_id) from None

    def _source(self, request_id, reference):
        root = getattr(self.settings, "grpc_import_root", None)
        if root is None:
            raise EngineFailure("IMPORT_ROOT_NOT_CONFIGURED", request_id)
        relative = PurePosixPath(reference)
        if (
            relative.is_absolute()
            or "\\" in reference
            or ":" in reference
            or not relative.parts
            or any(part in {"", ".", ".."} or RESERVED.match(part) for part in relative.parts)
        ):
            raise EngineFailure("IMPORT_REQUEST_INVALID", request_id)
        try:
            path = checked_local_path(Path(root) / Path(*relative.parts))
            path.relative_to(checked_local_path(root))
        except (StorageError, ValueError):
            raise EngineFailure("IMPORT_REQUEST_INVALID", request_id) from None
        return path

    def _stage(self, directory, ordinal, request_id, document, *, upload=None):
        """The file's ledger entry; a bad file fails alone, as the contract says."""
        entry = dict(
            ordinal=ordinal,
            document_id=document.document_id,
            version=document.version,
            filename=document.filename,
            content_sha256=document.content_sha256,
            error=None,
        )
        if not _format_ok(document):
            return dict(entry, error="IMPORT_FORMAT_UNSUPPORTED")
        target = directory / str(ordinal)
        if upload is not None:
            # The receiver already fsynced and verified the complete original.
            os.replace(upload, target)
            return entry
        if document.WhichOneof("input") == "content":
            target.write_bytes(document.content)
        else:
            path = self._source(request_id, document.source_ref)
            try:
                if path.stat().st_size > MAX_FILE_BYTES:
                    return dict(entry, error="IMPORT_FILE_TOO_LARGE")
                shutil.copyfile(path, target)
            except OSError:
                return dict(entry, error="IMPORT_SOURCE_UNAVAILABLE")
        digest = hashlib.sha256()
        with target.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != document.content_sha256:
            target.unlink()
            return dict(entry, error="IMPORT_CONTENT_MISMATCH")
        return entry

    def submit(self, request):
        self._check(request)
        return self._admit("SubmitImport", request, request.documents)

    def submit_stream(self, header, path, *, active):
        return self._admit("SubmitImportStream", header, (header,), upload=path, active=active)

    def _admit(self, method, request, documents, *, upload=None, active=None):
        request_id = request.request_id
        payload = hashlib.sha256(request.SerializeToString(deterministic=True)).hexdigest()
        with self._lock:
            if active is not None and not active():
                raise EngineFailure("IMPORT_CANCELLED", request_id)
            job = self._existing_mutation(request_id, method)
            if job is not None:
                if job["payload_sha256"] != payload:
                    raise EngineFailure("REQUEST_ID_CONFLICT", request_id)
                self._index_submission(job)
                return job
            self.deletions.check_import_versions(
                ((d.document_id, d.version, d.content_sha256) for d in documents),
                request_id,
            )
            for document in documents:
                known = self.registered_digest(document.document_id, document.version)
                if known is not None and known != document.content_sha256:
                    raise EngineFailure("IMPORT_VERSION_CONFLICT", request_id)
            job_id = uuid4().hex
            directory = checked_local_path(self.root / "staged" / job_id)
            directory.mkdir()
            try:
                files = [
                    self._stage(directory, ordinal, request_id, document, upload=upload)
                    for ordinal, document in enumerate(documents, 1)
                ]
                job = dict(
                    job_id=job_id,
                    submit_request_id=request_id,
                    submit_method=method,
                    workspace_id=self.workspace_id,
                    knowledge_base_id=self.knowledge_base_id,
                    payload_sha256=payload,
                    sequence=time.time_ns(),
                    created_at=time.time(),
                    phase="queued",
                    library_job=None,
                    stop_requested=False,
                    stop_requests=[],
                    resume_requests=[],
                    error=None,
                    files=files,
                )
                if active is not None and not active():
                    raise EngineFailure("IMPORT_CANCELLED", request_id)
                self._save(job)
            except BaseException:
                if not self._job_path(job_id).exists():
                    shutil.rmtree(directory, ignore_errors=True)
                raise
            self._index_submission(job)
        self._wake.set()
        return job

    # Stop and resume.

    def _status(self, job):
        if job["library_job"] is None:
            return None
        with Catalog(self.settings.data_dir) as catalog:
            return ImportJobs(catalog).status(job["library_job"])

    def _settled(self, job, status):
        """(state, error code) the caller sees, from one reading of the library's job."""
        if job["phase"] == "stopped":
            return "retryable_failed", "IMPORT_CANCELLED"
        if job["phase"] == "empty":
            return "completed_with_errors", None
        if job["phase"] == "queued":
            return "queued", None
        if job["error"]:
            return "retryable_failed", job["error"]
        if status is None:
            return "running", None
        # The catalog may already show a retryable result while the worker is
        # restoring retrieval, or still show the previous attempt before retry claims it.
        if job["phase"] == "running" and status["state"] == "retryable_failed":
            return "running", None
        if job["phase"] == "running" and status["state"] in TERMINAL:
            return "indexing", None  # Caller-facing document IDs are still being published.
        code = status["error_code"]
        if status["state"] == "retryable_failed" and code is None:
            code = next(
                (i["error_code"] for i in status["items"] if i["state"] == "retryable_failed"), None
            )
        return status["state"], code

    def can_resume(self, job):
        state, code = self._settled(job, self._status(job))
        return (
            state == "retryable_failed"
            and code not in NOT_RESUMABLE
            and not self.deletions.fenced(job["files"])
        )

    def stop(self, request_id, job_id):
        with self._lock:
            job = self._existing_mutation(request_id, "StopImport", job_id)
            if job is not None:
                return job  # A replay never stops a later attempt.
            job = self.load(job_id, request_id)
            job["stop_requests"].append(request_id)
            state, _ = self._settled(job, self._status(job))
            if state in TERMINAL or state == "retryable_failed":
                self._save(job)
                return job
            job["stop_requested"] = True
            if job["phase"] == "queued":
                job["phase"] = "stopped"
            self._save(job)
            return job

    def resume(self, request_id, job_id):
        with self._lock:
            job = self._existing_mutation(request_id, "ResumeImport", job_id)
            if job is not None:
                return job
            job = self.load(job_id, request_id)
            if self.deletions.fenced(job["files"], request_id):
                raise EngineFailure("DOCUMENT_VERSION_DELETED", request_id)
            if not self.can_resume(job):
                raise EngineFailure("IMPORT_NOT_RESUMABLE", request_id)
            job["resume_requests"].append(request_id)
            job["stop_requested"] = False
            job["error"] = None
            job["phase"] = "queued"
            self._save(job)
        self._wake.set()
        return job

    # The worker.

    def _recover(self):
        """A job left running by a dead process settles as interrupted, and can be resumed."""
        for job in self._all():
            if job["phase"] != "running":
                continue
            if job["library_job"] is not None:
                with (
                    import_lock(self.settings.data_dir),
                    Catalog(self.settings.data_dir) as catalog,
                ):
                    ImportJobs(catalog).stopped(job["library_job"], "IMPORT_INTERRUPTED")
                # Catalog success can commit just before the process stops
                # and before the worker persists caller-facing document IDs.
                self._remember_documents(job)
            else:
                job["error"] = "IMPORT_INTERRUPTED"
            job["phase"] = "finished"
            self._save(job)

    def _create_library_job(self, job):
        """Put the files in place and create the library's job; False when no file is left."""
        from kb_agent.ingestion.import_pipeline import pipeline_spec
        from kb_agent.retrieval.embedding import create_embedding

        usable = [entry for entry in job["files"] if entry["error"] is None]
        if not usable:
            return False
        names = []
        for entry in usable:
            # One path per document: a new version is a new revision of the same document.
            name = f"{self.file_directory(entry['document_id'])}/{entry['filename']}"
            target = checked_local_path(self.root / "files" / name)
            target.parent.mkdir(exist_ok=True)
            staged = checked_local_path(
                self.root / "staged" / job["job_id"] / str(entry["ordinal"])
            )
            shutil.copyfile(staged, target)
            names.append(name)
            entry["name"] = name
        spec = pipeline_spec(create_embedding(self.settings), self.settings)
        with import_lock(self.settings.data_dir), Catalog(self.settings.data_dir) as catalog:
            job["library_job"] = ImportJobs(catalog).create(self.root / "files", names, spec)
        return True

    def _remember_documents(self, job):
        """Which engine document each file became, once the library job has finished."""
        with Catalog(self.settings.data_dir) as catalog:
            items = ImportJobs(catalog).items(job["library_job"])
        usable = [entry for entry in job["files"] if entry["error"] is None]
        with self._lock:
            for entry, item in zip(usable, items, strict=True):
                if item["state"] == "succeeded":
                    _write(
                        self.root / "documents" / f"{item['doc_id']}.json",
                        dict(document_id=entry["document_id"], version=entry["version"]),
                    )

    def _execute(self, job):
        with self._lock:
            job = self.load(job["job_id"])
            if job["phase"] != "queued":
                return
            if self.deletions.fenced(job["files"]):
                job["phase"] = "stopped"
                self._save(job)
                return
            job["phase"] = "running"
            self._save(job)
        if job["library_job"] is None:
            usable = self._create_library_job(job)
            with self._lock:
                # Preparation runs outside the lock. Only publish the worker's
                # fields; Stop may have recorded an acknowledgement meanwhile.
                current = self.load(job["job_id"])
                current["library_job"] = job["library_job"]
                current["files"] = job["files"]
                if not usable:
                    current["phase"] = "empty"
                self._save(current)
            if not usable:
                return
        # A retry after a mapping write failed can reuse the completed library import.
        status = self._status(job)
        if status is None:
            raise ValueError("Missing library import job")
        if status["state"] not in TERMINAL:
            self.library.retry(job["library_job"])
        cancelled = False
        while self.library.busy:
            if self._closing.is_set():
                return
            current = self.load(job["job_id"])
            if current["stop_requested"] and not cancelled:
                self.library.cancel(job["library_job"])
                cancelled = True
            time.sleep(self.poll_seconds)
        self._remember_documents(job)
        with self._lock:
            current = self.load(job["job_id"])
            current["phase"] = "finished"
            self._save(current)

    def _loop(self):
        while not self._closing.is_set():
            queued = [job for job in self._all() if job["phase"] == "queued"]
            if not queued:
                self._wake.wait(1)
                self._wake.clear()
                continue
            try:
                self._working.set()
                self._execute(queued[0])
            except Exception as exc:
                code = getattr(exc, "code", "IMPORT_FAILED")
                if code == "IMPORT_BUSY":  # Maintenance holds the library; try again shortly.
                    with self._lock:
                        job = self.load(queued[0]["job_id"])
                        job["phase"] = "stopped" if job["stop_requested"] else "queued"
                        self._save(job)
                    time.sleep(self.poll_seconds)
                    continue
                with self._lock:
                    job = self.load(queued[0]["job_id"])
                    job["phase"] = "finished"
                    job["error"] = "IMPORT_FAILED"
                    self._save(job)
            finally:
                self._working.clear()

    # The wire form.

    def message(self, job, request_id=""):
        status = self._status(job)
        state, code = self._settled(job, status)
        message = engine_pb2.ImportJob(
            job_id=job["job_id"],
            submit_request_id=job["submit_request_id"],
            workspace_id=self.workspace_id,
            knowledge_base_id=self.knowledge_base_id,
            state=STATES[state],
            attempt=status["attempts"] if status else 0,
            stop_requested=job["stop_requested"],
            can_resume=(
                state == "retryable_failed"
                and code not in NOT_RESUMABLE
                and not self.deletions.fenced(job["files"], request_id)
            ),
            created_at=_timestamp(job["created_at"]),
            updated_at=_timestamp(job["updated_at"]),
        )
        if code:
            message.error.code = import_code(code)
            message.error.request_id = request_id
        items = iter(status["items"]) if status else iter(())
        for entry in job["files"]:
            message.files.append(self._file(entry, items, request_id))
        progress = (status or {}).get("progress")
        if progress:
            message.progress.phase = str(progress.get("phase") or "")
            for name in ("completed", "total", "reused"):
                value = progress.get(name)
                if type(value) is int and value >= 0:
                    setattr(message.progress, name, value)
        return message

    @staticmethod
    def _file(entry, items, request_id):
        item = None if entry["error"] else next(items, None)
        state = "permanent_failed" if entry["error"] else item["state"] if item else "pending"
        code = entry["error"] or (item["error_code"] if item else None)
        file = engine_pb2.ImportFile(
            document_id=entry["document_id"],
            version=entry["version"],
            stage=item["stage"] if item else "pending",
            completed=state not in {"pending", "running"},
            retryable=state == "retryable_failed",
            state=FILE_STATES[state],
        )
        if code:
            file.error.code = import_code(code)
            file.error.request_id = request_id
        return file
