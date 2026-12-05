"""Local conversation metadata. Content/evidence remain in authorized run records.

A reference in this store is never permission to read a run or reuse its evidence.
The caller owns run validation, source revalidation, activity and deletion cleanup.
"""

import re
import time
from uuid import uuid4

from kb_agent.storage.database import (
    StorageError,
    open_database,
    storage_errors,
    transaction,
)

IDENTIFIER = re.compile(r"[0-9a-f]{32}\Z")


def identifier(value):
    if type(value) is not str or not IDENTIFIER.fullmatch(value):
        raise StorageError("CONVERSATION_INVALID")
    return value


def text(value, limit, *, required=False):
    if (
        type(value) is not str
        or len(value) > limit
        or any(ord(c) < 32 and c not in "\n\t" for c in value)
        or required
        and not value.strip()
    ):
        raise StorageError("CONVERSATION_INVALID")
    return value.strip()


class ConversationStore:
    """One connection per thread; migrations remain explicit at library startup."""

    def __init__(self, data_dir):
        self.connection = open_database(data_dir)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.connection.close()

    @storage_errors
    def create(self, title, *, project_scope="", topic="", constraints=""):
        values = (
            identifier(uuid4().hex),
            text(title, 120, required=True),
            text(project_scope, 120),
            text(topic, 200),
            text(constraints, 1000),
            time.time(),
        )
        with transaction(self.connection):
            self.connection.execute(
                "INSERT INTO conversations(conversation_id,title,project_scope,topic,"
                "constraints_text,created_at,updated_at) VALUES (?,?,?,?,?,?,?)",
                (*values, values[-1]),
            )
        return self.get(values[0])

    @storage_errors
    def get(self, conversation_id):
        row = self.connection.execute(
            "SELECT * FROM conversations WHERE conversation_id=? AND deleted=0",
            (identifier(conversation_id),),
        ).fetchone()
        if row is None:
            raise StorageError("CONVERSATION_NOT_FOUND")
        result = dict(row)
        result["constraints"] = result.pop("constraints_text")
        result.pop("deleted")
        return result

    @storage_errors
    def list(self, *, project_scope=None, offset=0, limit=50):
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 100:
            raise StorageError("CONVERSATION_INVALID")
        params = []
        where = "deleted=0"
        if project_scope is not None:
            where += " AND project_scope=?"
            params.append(text(project_scope, 120))
        rows = self.connection.execute(
            f"SELECT conversation_id FROM conversations WHERE {where} "
            "ORDER BY updated_at DESC,conversation_id LIMIT ? OFFSET ?",
            (*params, limit, offset),
        ).fetchall()
        return [self.get(row[0]) for row in rows]

    def _expect(self, conversation_id, revision):
        row = self.get(conversation_id)
        if type(revision) is not int or revision != row["revision"]:
            raise StorageError("CONVERSATION_CHANGED")
        return row

    @storage_errors
    def update(self, conversation_id, revision, *, title, topic, constraints):
        # Project scope is immutable. Switching scope requires another conversation.
        values = (text(title, 120, required=True), text(topic, 200), text(constraints, 1000))
        with transaction(self.connection):
            self._expect(conversation_id, revision)
            self.connection.execute(
                "UPDATE conversations SET title=?,topic=?,constraints_text=?,"
                "revision=revision+1,updated_at=? WHERE conversation_id=?",
                (*values, time.time(), conversation_id),
            )
        return self.get(conversation_id)

    @storage_errors
    def turns(self, conversation_id, *, limit=20, before=None):
        current = self.get(conversation_id)
        if type(limit) is not int or not 1 <= limit <= 100:
            raise StorageError("CONVERSATION_INVALID")
        if before is not None and (type(before) is not int or before < 1):
            raise StorageError("CONVERSATION_INVALID")
        rows = self.connection.execute(
            "SELECT sequence,run_id,created_at FROM conversation_turns "
            "WHERE conversation_id=? AND generation=? AND (? IS NULL OR sequence<?) "
            "ORDER BY sequence DESC LIMIT ?",
            (conversation_id, current["generation"], before, before, limit),
        ).fetchall()
        return [dict(row) for row in reversed(rows)]

    @storage_errors
    def append(self, conversation_id, *, generation, revision, run_id):
        """Called only after a validated completed run is durable; false means stale."""
        identifier(conversation_id)
        identifier(run_id)
        if any(type(v) is not int or v < 0 for v in (generation, revision)):
            raise StorageError("CONVERSATION_INVALID")
        with transaction(self.connection):
            current = self.connection.execute(
                "SELECT generation,revision,deleted FROM conversations WHERE conversation_id=?",
                (conversation_id,),
            ).fetchone()
            if current is None or tuple(current) != (generation, revision, 0):
                return False
            existing = self.connection.execute(
                "SELECT conversation_id,generation FROM conversation_turns WHERE run_id=?",
                (run_id,),
            ).fetchone()
            if existing is not None:
                if tuple(existing) != (conversation_id, generation):
                    raise StorageError("CONVERSATION_CONFLICT")
                return True
            now = time.time()
            self.connection.execute(
                "INSERT INTO conversation_turns(conversation_id,generation,run_id,created_at) "
                "VALUES (?,?,?,?)",
                (conversation_id, generation, run_id, now),
            )
            self.connection.execute(
                "UPDATE conversations SET updated_at=? WHERE conversation_id=?",
                (now, conversation_id),
            )
        return True

    @storage_errors
    def clear(self, conversation_id, revision):
        """Forget context, retaining independent QA history and the reset watermark."""
        with transaction(self.connection):
            self._expect(conversation_id, revision)
            self.connection.execute(
                "UPDATE conversations SET topic='',constraints_text='',generation=generation+1,"
                "revision=revision+1,updated_at=? WHERE conversation_id=?",
                (time.time(), conversation_id),
            )
            self.connection.execute(
                "DELETE FROM conversation_turns WHERE conversation_id=?", (conversation_id,)
            )
        return self.get(conversation_id)

    @storage_errors
    def delete(self, conversation_id, revision):
        """Revoke first. Return run IDs for the owner's existing artifact deletion path.

        Keep only the tombstone and run IDs until cleanup; repeated deletion can
        resume after interruption. Deleted conversations never expose their turns.
        """
        identifier(conversation_id)
        with transaction(self.connection):
            row = self.connection.execute(
                "SELECT deleted FROM conversations WHERE conversation_id=?", (conversation_id,)
            ).fetchone()
            if row is None or not row[0]:
                self._expect(conversation_id, revision)
                self.connection.execute(
                    "UPDATE conversations SET title='',project_scope='',topic='',"
                    "constraints_text='',deleted=1,generation=generation+1,revision=revision+1,"
                    "updated_at=? WHERE conversation_id=?",
                    (time.time(), conversation_id),
                )
            return [
                r[0]
                for r in self.connection.execute(
                    "SELECT run_id FROM conversation_turns WHERE conversation_id=?",
                    (conversation_id,),
                )
            ]


def context_receipt(value):
    """Bounded dependency contract shared by history and deletion."""
    from copy import deepcopy

    try:
        expected = {
            "version",
            "project_scope",
            "topic",
            "constraints",
            "consulted_run_ids",
            "consulted_sha256",
            "recent_run_ids",
            "earlier_run_ids",
        }
        if type(value) is not dict or type(value.get("version")) is not int:
            raise ValueError
        if value["version"] == 2:
            expected.add("summary")
        if set(value) != expected or value["version"] not in (1, 2):
            raise ValueError
        for field, limit in (("project_scope", 120), ("topic", 200), ("constraints", 1000)):
            text(value[field], limit)
        for field, limit in (
            ("consulted_run_ids", 6),
            ("recent_run_ids", 3),
            ("earlier_run_ids", 3),
        ):
            ids = value[field]
            if type(ids) is not list or len(ids) > limit or len(set(ids)) != len(ids):
                raise ValueError
            for rid in ids:
                identifier(rid)
        consulted = value["consulted_run_ids"]
        selected = value["earlier_run_ids"] + value["recent_run_ids"]
        if (
            len(set(selected)) != len(selected)
            or [rid for rid in consulted if rid in selected] != selected
        ):
            raise ValueError
        hashes = value["consulted_sha256"]
        if (
            type(hashes) is not dict
            or set(hashes) != set(consulted)
            or any(
                type(h) is not str or not re.fullmatch(r"[0-9a-f]{64}", h) for h in hashes.values()
            )
        ):
            raise ValueError
        if value["version"] == 2:
            _summary_dependencies(value)
        return deepcopy(value)
    except Exception:
        raise StorageError("CONVERSATION_CONTEXT_UNAVAILABLE") from None


def _summary_dependencies(memory):
    """Storage shape only; readers must reconstruct the summary from source runs."""
    import json

    summary = memory["summary"]
    expected = {
        "version",
        "source_run_ids",
        "source_sha256",
        "payload",
        "response",
        "metadata",
        "result",
        "retained",
    }
    if (
        type(summary) is not dict
        or set(summary) != expected
        or summary["version"] != "history-summary-extract-v1"
        or type(summary["retained"]) is not bool
        or memory["earlier_run_ids"]
        or len(json.dumps(summary, ensure_ascii=False, allow_nan=False).encode("utf-8"))
        > 128 * 1024
    ):
        raise ValueError
    ids = summary["source_run_ids"]
    if type(ids) is not list or not 1 <= len(ids) <= 3 or len(set(ids)) != len(ids):
        raise ValueError
    for rid in ids:
        identifier(rid)
    selected = ids + memory["recent_run_ids"]
    if (
        len(set(selected)) != len(selected)
        or [rid for rid in memory["consulted_run_ids"] if rid in selected] != selected
        or summary["source_sha256"] != {rid: memory["consulted_sha256"][rid] for rid in ids}
        or any(
            type(summary[key]) is not dict for key in ("payload", "response", "metadata", "result")
        )
    ):
        raise ValueError


def context_run_digest(run):
    import hashlib
    import json

    return hashlib.sha256(
        json.dumps(
            run, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    ).hexdigest()
