"""Project memory (#42, B): constraints a user saves for a project scope.

Long-term memory across conversations, deliberately small and explicit: one saved
constraints text per project scope, written only through the API by the user, never
learned from answers, pages or model output. A new conversation in that scope that
gives no constraints starts from a copy (later edits never change existing
conversations); from there it is ordinary conversation constraints, with their rules:
they shape intent, never evidence.

Kept in one JSON file beside the catalog rather than a schema migration, so libraries
need no upgrade. Callers serialize access (the conversation service's activity and
import locks); writes are atomic, and a revision guards against lost updates.
"""

import json
import os
import time
from uuid import uuid4

from kb_agent.storage.conversations import text
from kb_agent.storage.database import StorageError, checked_local_path

FILE = "project-memory.json"
VERSION = 1
MAX_SCOPES = 200
MAX_BYTES = 512 * 1024


class ProjectMemory:
    def __init__(self, data_dir):
        self.path = checked_local_path(data_dir) / FILE

    def _read(self):
        try:
            if not self.path.exists():
                return {}
            raw = self.path.read_bytes()
            if len(raw) > MAX_BYTES:
                raise ValueError
            value = json.loads(raw.decode("utf-8"))
            if type(value) is not dict or value.get("version") != VERSION:
                raise ValueError
            scopes = value["scopes"]
            if type(scopes) is not dict or len(scopes) > MAX_SCOPES:
                raise ValueError
            for scope, item in scopes.items():
                text(scope, 120)
                if (
                    type(item) is not dict
                    or set(item) != {"constraints", "revision", "updated_at"}
                    or type(item["revision"]) is not int
                    or item["revision"] < 1
                    or type(item["updated_at"]) not in (int, float)
                ):
                    raise ValueError
                text(item["constraints"], 1000, required=True)
            return scopes
        except StorageError:
            raise StorageError("CONVERSATION_STORAGE_FAILED") from None
        except (OSError, ValueError, KeyError, UnicodeError):
            raise StorageError("CONVERSATION_STORAGE_FAILED") from None

    def _write(self, scopes):
        raw = json.dumps(
            dict(version=VERSION, scopes=scopes), ensure_ascii=False, allow_nan=False
        ).encode("utf-8")
        if len(raw) > MAX_BYTES or len(scopes) > MAX_SCOPES:
            raise StorageError("CONVERSATION_INVALID")
        temporary = self.path.with_name(uuid4().hex + ".tmp")
        try:
            with temporary.open("xb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            for attempt in range(20):
                try:
                    os.replace(temporary, self.path)
                    break
                except OSError as exc:
                    # A short-lived reader may hold the file without FILE_SHARE_DELETE.
                    if getattr(exc, "winerror", None) not in {32, 33} or attempt == 19:
                        raise
                    time.sleep(0.025)
        except OSError:
            raise StorageError("CONVERSATION_STORAGE_FAILED") from None
        finally:
            try:
                if temporary.is_file():
                    temporary.unlink()
            except OSError:
                pass

    def get(self, project_scope):
        """The scope's saved memory; revision 0 and empty constraints when none."""
        scope = text(project_scope, 120)
        item = self._read().get(scope)
        if item is None:
            return dict(project_scope=scope, constraints="", revision=0, updated_at=None)
        return dict(project_scope=scope, **item)

    def save(self, project_scope, revision, *, constraints):
        """Create (revision 0) or replace (the current revision) the scope's constraints."""
        scope = text(project_scope, 120)
        value = text(constraints, 1000, required=True)
        scopes = self._read()
        current = scopes.get(scope, {}).get("revision", 0)
        if type(revision) is not int or revision != current:
            raise StorageError("CONVERSATION_CHANGED")
        scopes[scope] = dict(constraints=value, revision=current + 1, updated_at=time.time())
        self._write(scopes)
        return self.get(scope)

    def delete(self, project_scope, revision):
        scope = text(project_scope, 120)
        scopes = self._read()
        if scope not in scopes:
            raise StorageError("CONVERSATION_NOT_FOUND")
        if type(revision) is not int or revision != scopes[scope]["revision"]:
            raise StorageError("CONVERSATION_CHANGED")
        del scopes[scope]
        self._write(scopes)
        return dict(deleted=True, project_scope=scope)
