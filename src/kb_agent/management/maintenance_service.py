"""Library maintenance coordination; browser inputs contain IDs, never file paths."""

import json
from functools import wraps

from kb_agent.storage.catalog import Catalog
from kb_agent.storage.database import StorageError
from kb_agent.storage.import_jobs import import_lock
from kb_agent.storage.maintenance import (
    ACTIONS,
    create_job,
    delete_ids,
    job_state,
    metadata,
    update_metadata_batch,
)
from kb_agent.storage.qa_runs import RunStore


def serialized_view(function):
    @wraps(function)
    def read(self, *args, **kwargs):
        with self._lock:
            return function(self, *args, **kwargs)

    return read


class MaintenanceService:
    def maintenance(self, action, params):
        from kb_agent.management.library import LibraryError

        with self._lock:
            self._available()
            if self._active or not self._activity.acquire(blocking=False):
                raise LibraryError("IMPORT_BUSY")
            try:
                if action not in ACTIONS:
                    raise LibraryError("MAINTENANCE_REQUEST_INVALID")
                if action == "delete_run":
                    expected = self.settings.data_dir / "app-runs"
                    store = getattr(self, "_run_store", RunStore(expected))
                    if (
                        not isinstance(store, RunStore)
                        or store.directory.absolute() != expected.absolute()
                    ):
                        raise StorageError("MAINTENANCE_REQUEST_INVALID")
                with (
                    import_lock(self.settings.data_dir),
                    Catalog(self.settings.data_dir) as catalog,
                ):
                    if action == "delete":
                        for doc_id in delete_ids(params):
                            catalog.document(doc_id)
                    identifier = create_job(catalog, action, params)
                self._cancel.clear()
                self._active = {
                    "job_id": identifier,
                    "kind": "maintenance",
                    "action": action,
                    "stage": "preparing",
                }
                if action == "delete":
                    self._active["doc_ids"] = delete_ids(params)
                self._launch(lambda: self._maintain(identifier))
                return {"job_id": identifier}
            except BaseException:
                self._active = None
                self._activity.release()
                raise

    def _maintain(self, identifier):
        from kb_agent.storage.maintenance import clean_staging

        try:
            if self._retrieval is not None:
                self._retrieval.pause()
            with self._lock:
                self._available()
                self._active["stage"] = "running"
            self._run_operation(
                "maintenance", identifier, check=self._operation_check("maintenance")
            )
            with import_lock(self.settings.data_dir):
                clean_staging(self.settings.data_dir)
        except Exception as exc:
            try:
                if not self._cleanup_failed:
                    with import_lock(self.settings.data_dir):
                        clean_staging(self.settings.data_dir)
                        with Catalog(self.settings.data_dir) as catalog:
                            if job_state(catalog, identifier)["state"] != "succeeded":
                                job_state(
                                    catalog,
                                    identifier,
                                    state="failed",
                                    code=getattr(exc, "code", "MAINTENANCE_FAILED"),
                                )
            except Exception:
                self._cleanup_failed = True
                self._error = "LIBRARY_CLEANUP_FAILED"
        finally:
            try:
                if (
                    not self._stop.is_set()
                    and not self._cleanup_failed
                    and self._retrieval is not None
                ):
                    self._active["stage"] = "restoring"
                    self._retrieval.start()
            except Exception:
                self._error = "LIBRARY_RETRIEVAL_RESTART_FAILED"
            finally:
                with self._lock:
                    self._active = None
                self._activity.release()

    @serialized_view
    def maintenance_state(self):
        self._available()
        with self._lock:
            active = dict(self._active) if self._active else None
        with Catalog(self.settings.data_dir) as catalog:
            jobs = [
                job_state(catalog, row[0])
                for row in catalog._connection.execute(
                    "SELECT job_id FROM maintenance_jobs ORDER BY created_at DESC LIMIT 10"
                )
            ]
        return {"active": active, "jobs": jobs}

    def update_metadata(self, doc_id, values):
        if not self._activity.acquire(blocking=False):
            raise StorageError("IMPORT_BUSY")
        try:
            self._available()
            with import_lock(self.settings.data_dir), Catalog(self.settings.data_dir) as catalog:
                return metadata(catalog, doc_id, values)
        finally:
            self._activity.release()

    def update_metadata_batch(self, identifiers, patch):
        if not self._activity.acquire(blocking=False):
            raise StorageError("IMPORT_BUSY")
        try:
            self._available()
            with import_lock(self.settings.data_dir), Catalog(self.settings.data_dir) as catalog:
                return update_metadata_batch(catalog, identifiers, patch)
        finally:
            self._activity.release()

    @serialized_view
    def retry_maintenance(self, identifier):
        self._available()
        if self._active:
            raise StorageError("IMPORT_BUSY")
        with Catalog(self.settings.data_dir) as catalog:
            row = catalog._connection.execute(
                "SELECT * FROM maintenance_jobs WHERE job_id=?", (identifier,)
            ).fetchone()
            if row is None or row["state"] not in {"failed", "queued", "running"}:
                raise StorageError("MAINTENANCE_REQUEST_INVALID")
            # Retired desktop jobs remain readable but cannot be submitted again.
            if row["action"] not in ACTIONS:
                raise StorageError("MAINTENANCE_REQUEST_INVALID")
        params = json.loads(row["params_json"])
        # A manually requested retry is a new action, not the original POST receipt.
        params.pop("client_action_id", None)
        return self.maintenance(row["action"], params)

    def cancel_maintenance(self, identifier):
        with self._lock:
            if (
                not self._active
                or self._active.get("kind") != "maintenance"
                or self._active["job_id"] != identifier
                or self._active["stage"] == "restoring"
            ):
                raise StorageError("MAINTENANCE_REQUEST_INVALID")
            self._cancel.set()
            self._active["stage"] = "cancelling"
        return {"job_id": identifier}
