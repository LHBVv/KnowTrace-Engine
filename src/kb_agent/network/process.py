"""Immutable per-run receipts for all accepted tool observations, not just citations."""

import hashlib
import json
from dataclasses import asdict

from kb_agent.grounding.mixed_evidence import _same
from kb_agent.network.control import WebError
from kb_agent.network.files import FILE_LOCK, checked, read, write
from kb_agent.network.snapshots import ID, SnapshotRef

MAX_BYTES = 256 * 1024


class ProcessStore:
    def __init__(self, directory):
        self.root = checked(directory)

    def path(self, identifier):
        if type(identifier) is not str or not ID.fullmatch(identifier):
            raise WebError("WEB_ACCESS_BLOCKED")
        return checked(self.root / (identifier + ".json"))

    def save(self, run, session):
        session.check_current()
        dependencies = session.history_dependencies()
        value = dict(
            version=1,
            run_id=session.run_id,
            corpus_id=run["corpus_id"],
            session_id=run["mixed_session_id"],
            source_mode=run["mixed_evidence"]["source_mode"],
            question=run["question"],
            steps=run.get("agent_process", []),
            urls=dependencies["urls"],
            snapshots=[asdict(ref) for ref in dependencies["snapshots"]],
        )
        if run["request_id"] != session.run_id or len(value["steps"]) > 16:
            raise WebError("WEB_STORAGE_FAILED")
        raw = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
        if len(raw) > MAX_BYTES:
            raise WebError("WEB_STORAGE_FAILED")
        with FILE_LOCK:
            session.check_current()
            write(self.path(session.run_id), raw, immutable=True)
        session.check_current()
        return dict(run_id=session.run_id, sha256=hashlib.sha256(raw).hexdigest())

    def delete_run(self, run_id):
        with FILE_LOCK:
            try:
                self.path(run_id).unlink(missing_ok=True)
            except Exception:
                raise WebError("WEB_STORAGE_FAILED") from None

    def load(self, run, reader, *, access=True):
        """Verify the receipt; ``access=False`` skips current URL/snapshot checks.

        Integrity-only reads serve display-only projections of the steps; the
        process view itself always rechecks every observed URL and page.
        """
        try:
            reader.check()
            ref = run["network_process"]
            if set(ref) != {"run_id", "sha256"} or ref["run_id"] != run["request_id"]:
                raise ValueError
            with FILE_LOCK:
                raw = read(self.path(ref["run_id"]), MAX_BYTES)
            if hashlib.sha256(raw).hexdigest() != ref["sha256"]:
                raise ValueError
            value = json.loads(raw)
            if (
                set(value)
                != {
                    "version",
                    "run_id",
                    "corpus_id",
                    "session_id",
                    "source_mode",
                    "question",
                    "steps",
                    "urls",
                    "snapshots",
                }
                or type(value["version"]) is not int
                or value["version"] != 1
                or value["run_id"] != run["request_id"]
                or value["corpus_id"] != run["corpus_id"]
                or not ID.fullmatch(value["session_id"])
                or value["session_id"] != run["mixed_session_id"]
                or value["source_mode"] != run["mixed_evidence"]["source_mode"]
                or value["question"] != run["question"]
                or not _same(value["steps"], run["agent_process"])
                or type(value["steps"]) is not list
                or len(value["steps"]) > 16
                or type(value["urls"]) is not list
                or len(value["urls"]) > 10
                or type(value["snapshots"]) is not list
                or len(value["snapshots"]) > 4
            ):
                raise ValueError
            if access:
                for url in value["urls"]:
                    reader.check_url(url)
                for snapshot in value["snapshots"]:
                    reader.read_snapshot(SnapshotRef(**snapshot))
            reader.check()
            return value
        except Exception:
            raise WebError("WEB_ACCESS_BLOCKED") from None
