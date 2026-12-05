"""Local content-bearing run records. Not anonymous diagnostics or customer import."""

import json
import os
import re
import threading
import time
from pathlib import Path
from uuid import uuid4

RUN_ID = re.compile(r"[0-9a-f]{32}\Z")
MAX_RUN_BYTES = 2 * 1024 * 1024
_RUN_LOCK = threading.RLock()


class RunStoreError(ValueError):
    pass


class RunStore:
    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self._lock = _RUN_LOCK

    def _path(self, run_id):
        if type(run_id) is not str or not RUN_ID.fullmatch(run_id):
            raise RunStoreError("RUN_NOT_FOUND")
        path = self.directory / (run_id + ".json")
        if any(p.is_symlink() or p.is_junction() for p in (path, *path.parents)):
            raise RunStoreError("RUN_STORAGE_FAILED")
        return path

    def _deletion_path(self, run_id):
        path = self._path(run_id).parent / ".deleted" / (run_id + ".json")
        if any(p.is_symlink() or p.is_junction() for p in (path, *path.parents)):
            raise RunStoreError("RUN_STORAGE_FAILED")
        return path

    def is_deleted(self, run_id):
        # Any marker, even a damaged one, denies reads and later writes.
        with self._lock:
            return self._deletion_path(run_id).exists()

    def deleted_ids(self):
        with self._lock:
            directory = self._deletion_path("0" * 32).parent
            if not directory.exists():
                return set()
            result = set()
            for path in directory.iterdir():
                identifier = path.stem
                if path.suffix != ".json" or not RUN_ID.fullmatch(identifier):
                    raise RunStoreError("RUN_STORAGE_FAILED")
                if not self._deletion_path(identifier).is_file():
                    raise RunStoreError("RUN_STORAGE_FAILED")
                result.add(identifier)
            return result

    def exists(self, run_id):
        """Whether the ID was ever used here: a record file, even a damaged one, or a marker."""
        with self._lock:
            return self._path(run_id).exists() or self._deletion_path(run_id).exists()

    def mark_deleted(self, run_id):
        with self._lock:
            try:
                path = self._deletion_path(run_id)
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists():
                    if not path.is_file():
                        raise ValueError
                    with path.open("r+b") as stream:
                        os.fsync(stream.fileno())
                    return
                with path.open("xb") as stream:
                    stream.flush()
                    os.fsync(stream.fileno())
            except Exception:
                raise RunStoreError("RUN_STORAGE_FAILED") from None

    def remove_record(self, run_id):
        with self._lock:
            if not self.is_deleted(run_id):
                raise RunStoreError("RUN_STORAGE_FAILED")
            self._path(run_id).unlink(missing_ok=True)

    def save(self, run):
        # Readers in this process must close their Windows handles before replace.
        with self._lock:
            self._save(run)

    def _save(self, run):
        temporary = None
        try:
            path = self._path(run["request_id"])
            if self.is_deleted(run["request_id"]):
                raise ValueError
            raw = json.dumps(run, ensure_ascii=False, allow_nan=False).encode("utf-8")
            if len(raw) > MAX_RUN_BYTES:
                raise ValueError
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(uuid4().hex + ".tmp")
            with temporary.open("xb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            for attempt in range(20):
                try:
                    os.replace(temporary, path)
                    break
                except OSError as exc:
                    # A scanner or another short-lived reader can hold a handle
                    # without FILE_SHARE_DELETE. Do not retry disk/ACL failures.
                    if getattr(exc, "winerror", None) not in {32, 33} or attempt == 19:
                        raise
                    time.sleep(0.025)
        except Exception:
            raise RunStoreError("RUN_STORAGE_FAILED") from None
        finally:
            try:
                if temporary is not None and temporary.is_file():
                    temporary.unlink()
            except OSError:
                pass

    def load(self, run_id):
        with self._lock:
            return self._load(run_id)

    def _load(self, run_id):
        try:
            if self.is_deleted(run_id):
                raise RunStoreError("RUN_DELETED")
            with self._path(run_id).open("rb") as stream:
                raw = stream.read(MAX_RUN_BYTES + 1)
            if len(raw) > MAX_RUN_BYTES:
                raise ValueError
            record = json.loads(raw)
            if record["request_id"] != run_id:
                raise ValueError
            return record
        except RunStoreError as exc:
            if str(exc) == "RUN_DELETED":
                raise
            raise RunStoreError("RUN_NOT_FOUND") from None
        except Exception:
            raise RunStoreError("RUN_NOT_FOUND") from None

    def settle_interrupted(self, code="QA_INTERRUPTED"):
        """Mark runs a crashed process left in ``started`` as failed.

        Call once when the owning service starts, before it answers questions: a
        record can only be ``started`` while its process is alive, so at startup
        every such record is an interrupted run. Damaged or foreign files are left
        alone and deleted runs stay denied. Returns the number of records changed.
        """
        if not re.fullmatch(r"[A-Z][A-Z0-9_]{0,63}", code):
            raise RunStoreError("RUN_STORAGE_FAILED")
        settled = 0
        with self._lock:
            if not self.directory.is_dir():
                return 0
            for path in sorted(self.directory.iterdir()):
                identifier = path.stem
                if path.suffix != ".json" or not RUN_ID.fullmatch(identifier):
                    continue
                try:
                    run = self._load(identifier)
                except RunStoreError:
                    continue
                if run.get("state") != "started":
                    continue
                run.update(state="failed", error_code=code, failed_stage="interrupted")
                self._save(run)
                settled += 1
        return settled
