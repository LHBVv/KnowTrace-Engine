"""Library state and existing import jobs with explicit resource ownership."""

import os
import threading
from pathlib import Path

from kb_agent.management.maintenance_service import MaintenanceService, serialized_view
from kb_agent.storage.catalog import Catalog
from kb_agent.storage.database import StorageError, checked_local_path, transaction
from kb_agent.storage.import_jobs import TERMINAL, ImportJobs, import_lock


class LibraryError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


class LibraryService(MaintenanceService):
    def __init__(self, settings, *, operation_runner=None):
        self.settings = settings
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._threads = set()
        self._active = None
        self._cancel = threading.Event()
        self._run_errors = {}
        self._error = None
        self._initialized = False
        self._cleanup_failed = False
        self._activity = threading.Lock()
        self._retrieval = None
        self._run_operation = operation_runner or self._execute_operation
        self._lease = None

    def bind(self, activity, retrieval):
        self._activity, self._retrieval = activity, retrieval

    @property
    def busy(self):
        with self._lock:
            return self._active is not None

    @serialized_view
    def initialize(self):
        if self._initialized or self._stop.is_set():
            return
        try:
            from kb_agent.storage.maintenance import clean_staging
            from kb_agent.storage.run_artifacts import resume_conversation_deletions

            checked_local_path(self.settings.data_dir / "storage").mkdir(
                parents=True, exist_ok=True
            )
            self._lease = import_lock(self.settings.data_dir, owner=True)
            self._lease.__enter__()
            with import_lock(self.settings.data_dir):
                clean_staging(self.settings.data_dir)
                with Catalog(self.settings.data_dir, initialize=True) as catalog:
                    with transaction(catalog._connection):
                        catalog._connection.execute(
                            "UPDATE maintenance_jobs SET state='failed',error_code='MAINTENANCE_INTERRUPTED' WHERE state IN ('queued','running')"
                        )
                    resume_conversation_deletions(catalog, self.settings.data_dir)
            self._initialized = True
        except StorageError as exc:
            self._error = exc.code

    def _available(self):
        if self._stop.is_set():
            raise LibraryError("LIBRARY_CLOSED")
        if self._cleanup_failed:
            raise LibraryError("LIBRARY_CLEANUP_FAILED")
        if not self._initialized:
            raise LibraryError(self._error or "LIBRARY_NOT_READY")

    def _launch(self, function):
        def work():
            try:
                function()
            finally:
                with self._lock:
                    self._threads.discard(threading.current_thread())

        thread = threading.Thread(target=work, name="library-task", daemon=True)
        self._threads.add(thread)
        try:
            thread.start()
        except BaseException:
            self._threads.discard(thread)
            raise

    def _operation_check(self, operation):
        cancellation = self._cancel

        def check():
            if self._stop.is_set() or cancellation.is_set():
                if operation == "import":
                    from kb_agent.ingestion.import_pipeline import ImportCancelled

                    raise ImportCancelled()
                raise StorageError("MAINTENANCE_CANCELLED")

        return check

    def _execute_operation(self, operation, job_id, *, check):
        check()
        if operation == "maintenance":
            from kb_agent.management.maintenance import run

            return run(self.settings, job_id, check=check)
        if operation == "import":
            from kb_agent.ingestion.import_pipeline import ImportRunner
            from kb_agent.retrieval.embedding import create_embedding

            with Catalog(self.settings.data_dir) as catalog:
                return ImportRunner(
                    catalog, self.settings, create_embedding(self.settings), check=check
                ).run(job_id)
        raise LibraryError("LIBRARY_OPERATION_INVALID")

    def retry(self, job_id):
        with self._lock:
            self._available()
            if self._active or not self._activity.acquire(blocking=False):
                raise LibraryError("IMPORT_BUSY")
            try:
                with (
                    import_lock(self.settings.data_dir),
                    Catalog(self.settings.data_dir) as catalog,
                ):
                    if ImportJobs(catalog).job(job_id)["state"] in TERMINAL:
                        raise LibraryError("IMPORT_TERMINAL")
                self._begin(job_id)
            except BaseException:
                self._activity.release()
                raise
            return {"job_id": job_id}

    @serialized_view
    def remove_import_revisions(self, resolve):
        """Switch new queries to the surviving revisions before acknowledging a deletion."""
        from kb_agent.management.maintenance import remove_import_revisions

        self._available()
        if not self._activity.acquire(blocking=False):
            raise LibraryError("IMPORT_BUSY")
        try:
            with import_lock(self.settings.data_dir), Catalog(self.settings.data_dir) as catalog:
                targets, retained = resolve(catalog)
                remove_import_revisions(catalog, self.settings, targets - retained)
            if self._retrieval is not None:
                self._retrieval.refresh()
        finally:
            self._activity.release()

    def _begin(self, job_id):
        self._cancel = threading.Event()
        self._active = {"job_id": job_id, "stage": "preparing"}
        self._run_errors.pop(job_id, None)
        try:
            self._launch(lambda: self._import(job_id))
        except BaseException:
            self._active = None
            raise

    def cancel(self, job_id):
        with self._lock:
            self._available()
            if self._active:
                if self._active["job_id"] != job_id:
                    raise LibraryError("IMPORT_BUSY")
                if self._active["stage"] == "restoring":
                    raise LibraryError("IMPORT_RESTORING")
                self._cancel.set()
                self._active["stage"] = "cancelling"
            else:
                if not self._activity.acquire(blocking=False):
                    raise LibraryError("IMPORT_BUSY")
                try:
                    with (
                        import_lock(self.settings.data_dir),
                        Catalog(self.settings.data_dir) as catalog,
                    ):
                        ImportJobs(catalog).stopped(job_id)
                    self._run_errors.pop(job_id, None)
                finally:
                    self._activity.release()
            return {"job_id": job_id}

    def _import(self, job_id):
        try:
            if self._retrieval is not None:
                self._retrieval.pause()
            with self._lock:
                self._available()
                if self._cancel.is_set():
                    raise LibraryError("IMPORT_CANCELLED")
                self._active["stage"] = "running"
            result = self._run_operation("import", job_id, check=self._operation_check("import"))
            if isinstance(result, dict) and result.get("error_code") == "LIBRARY_CLEANUP_FAILED":
                raise LibraryError("LIBRARY_CLEANUP_FAILED")
        except Exception as exc:
            from kb_agent.ingestion.import_source import ImportFailure

            code = (
                exc.code
                if isinstance(exc, (LibraryError, StorageError, ImportFailure))
                else "IMPORT_FAILED"
            )
            with self._lock:
                self._run_errors[job_id] = code
                if code == "LIBRARY_CLEANUP_FAILED":
                    self._cleanup_failed = True
                    self._error = code
            try:
                # The synchronous operation has returned and released import_lock.
                if self._cleanup_failed:
                    raise LibraryError("LIBRARY_CLEANUP_FAILED")
                with (
                    import_lock(self.settings.data_dir),
                    Catalog(self.settings.data_dir) as catalog,
                ):
                    ImportJobs(catalog).stopped(job_id, code)
            except Exception:
                pass  # The in-memory code remains visible; never race another writer.
        finally:
            try:
                if (self._cancel.is_set() or self._stop.is_set()) and not self._cleanup_failed:
                    try:
                        with (
                            import_lock(self.settings.data_dir),
                            Catalog(self.settings.data_dir) as catalog,
                        ):
                            ImportJobs(catalog).stopped(job_id)
                        with self._lock:
                            self._run_errors.pop(job_id, None)
                    except Exception:
                        with self._lock:
                            self._run_errors[job_id] = "IMPORT_CANCEL_FAILED"
                with self._lock:
                    restore = (
                        not self._stop.is_set()
                        and not self._cleanup_failed
                        and self._retrieval is not None
                    )
                    if restore:
                        self._active["stage"] = "restoring"
                if restore:
                    try:
                        self._retrieval.start()
                    except Exception:
                        with self._lock:
                            self._error = "LIBRARY_RETRIEVAL_RESTART_FAILED"
                    else:
                        with self._lock:
                            if self._error == "LIBRARY_RETRIEVAL_RESTART_FAILED":
                                self._error = None
            finally:
                with self._lock:
                    self._active = None
                self._activity.release()

    @serialized_view
    def detail(self, job_id):
        self._available()
        with Catalog(self.settings.data_dir) as catalog:
            jobs = ImportJobs(catalog)
            with transaction(catalog._connection, write=False):
                status = jobs.status(job_id)
                items = jobs.items(job_id)
            paths = [Path(item["root_path"]) / item["relative_path"] for item in items]
            common = (
                Path(os.path.commonpath([str(path.parent) for path in paths])) if paths else None
            )
            for view, path in zip(status["items"], paths, strict=True):
                view["name"] = path.relative_to(common).as_posix()
            archive = catalog._connection.execute(
                "SELECT s.root_path FROM archive_jobs a JOIN sources s ON s.source_id=a.source_id WHERE a.job_id=?",
                (job_id,),
            ).fetchone()
            if archive:
                for view, item in zip(status["items"], items, strict=True):
                    view["name"] = f"{Path(archive[0]).name} → {item['relative_path']}"
            return status

    @serialized_view
    def state(self, offset=0, *, query="", status="all", removed=False):
        if (
            type(query) is not str
            or len(query) > 200
            or any(ord(char) < 32 for char in query)
            or status not in {"all", "usable", "attention"}
            or type(removed) is not bool
        ):
            raise LibraryError("LIBRARY_FILTER_INVALID")
        with self._lock:
            active = dict(self._active) if self._active else None
            errors, error = dict(self._run_errors), self._error
        value = dict(
            enabled=True,
            corpus=getattr(self._retrieval, "corpus", "builtin-synthetic-v1"),
            available=self._initialized and not self._stop.is_set() and not self._cleanup_failed,
            busy=self._activity.locked(),
            active=active,
            error_code=error,
            jobs=[],
            documents=[],
            total=0,
            offset=offset,
            limit=50,
        )
        if not value["available"]:
            return value
        with Catalog(self.settings.data_dir) as catalog:
            jobs = ImportJobs(catalog)
            with transaction(catalog._connection, write=False):
                ids = [
                    r[0]
                    for r in catalog._connection.execute(
                        "SELECT job_id FROM import_jobs ORDER BY state IN ('succeeded', 'completed_with_errors'), rowid DESC LIMIT 10"
                    )
                ]
                if active and active.get("kind") != "maintenance" and active["job_id"] not in ids:
                    ids.insert(0, active["job_id"])
                for identifier in ids:
                    job_status = jobs.status(identifier)
                    items = job_status.pop("items")
                    job_status["failures"] = [item for item in items if item["error_code"]][:10]
                    job_status["current_item"] = next(
                        (item for item in items if item["state"] == "running"), None
                    )
                    job_status["can_retry"] = not active and job_status["state"] not in TERMINAL
                    job_status["can_cancel"] = (
                        active["job_id"] == identifier
                        and active["stage"] in {"preparing", "running"}
                        if active
                        else job_status["state"] not in TERMINAL
                        and job_status["error_code"] != "IMPORT_CANCELLED"
                    )
                    job_status["run_error"] = errors.get(identifier)
                    value["jobs"].append(job_status)
                joins = (
                    " FROM documents d JOIN sources s ON s.source_id=d.source_id "
                    "LEFT JOIN archive_sources a ON a.source_id=s.source_id "
                    "LEFT JOIN archive_members m ON m.doc_id=d.doc_id "
                )
                usable = "d.deleted=0 AND d.processing_state='succeeded' AND coalesce(m.active,1)=1"
                pending = (
                    active.get("doc_ids", []) if active and active.get("action") == "delete" else []
                )
                deleted_filter = "d.deleted=1" if removed else "d.deleted=0"
                arguments = []
                if pending and not removed:
                    deleted_filter += " OR d.doc_id IN (" + ",".join("?" for _ in pending) + ")"
                    arguments.extend(pending)
                where = (
                    " WHERE ("
                    + deleted_filter
                    + ") AND (instr(lower(d.relative_path),lower(?))>0 OR (a.source_id IS NOT NULL AND instr(lower(s.root_path),lower(?))>0))"
                )
                arguments.extend([query.strip(), query.strip()])
                value["counts"] = {
                    "all": catalog._connection.execute(
                        "SELECT count(*)" + joins + where, arguments
                    ).fetchone()[0],
                    "usable": catalog._connection.execute(
                        "SELECT count(*)" + joins + where + " AND (" + usable + ")", arguments
                    ).fetchone()[0],
                }
                value["counts"]["attention"] = value["counts"]["all"] - value["counts"]["usable"]
                if status != "all":
                    where += " AND " + (
                        "(" + usable + ")" if status == "usable" else "NOT (" + usable + ")"
                    )
                value["total"] = catalog._connection.execute(
                    "SELECT count(*)" + joins + where, arguments
                ).fetchone()[0]
                value["documents"] = [
                    dict(row)
                    for row in catalog._connection.execute(
                        "SELECT d.doc_id, d.relative_path AS name, d.processing_state, "
                        "d.current_revision AS revision, d.error_code, d.deleted, coalesce(m.active,1) AS in_current_scope, "
                        "CASE WHEN a.source_id IS NOT NULL THEN s.root_path END AS archive_path, "
                        "(SELECT j.started_at FROM import_items i JOIN import_jobs j ON j.job_id=i.job_id WHERE i.doc_id=d.doc_id ORDER BY j.rowid DESC LIMIT 1) AS imported_at, "
                        "(SELECT i.job_id FROM import_items i JOIN import_jobs j ON j.job_id=i.job_id WHERE i.doc_id=d.doc_id ORDER BY j.rowid DESC LIMIT 1) AS import_job_id "
                        + joins
                        + where
                        + " ORDER BY d.rowid DESC LIMIT 50 OFFSET ?",
                        [*arguments, offset],
                    )
                ]
                for document in value["documents"]:
                    archive_path = document.pop("archive_path")
                    if archive_path:
                        document["name"] = f"{Path(archive_path).name} → {document['name']}"
                    document["archive"] = bool(archive_path)
                    from kb_agent.storage.maintenance import metadata

                    document["metadata"] = (
                        metadata(catalog, document["doc_id"]) if not document["deleted"] else {}
                    )
        return value

    def close(self, *, retain_lease=False, close_retrieval=True):
        with self._lock:
            self._stop.set()
            threads = list(self._threads)
        failed = False
        settled = True
        for thread in threads:
            try:
                thread.join(timeout=6)
                failed |= thread.is_alive()
                settled &= not thread.is_alive()
            except Exception:
                failed = True
                settled = False
        if settled and close_retrieval and self._retrieval is not None:
            try:
                self._retrieval.close()
            except Exception:
                failed = True
        if failed:
            raise LibraryError("LIBRARY_CLEANUP_FAILED")
        if self._lease is not None and not retain_lease:
            self._lease.__exit__(None, None, None)
            self._lease = None
