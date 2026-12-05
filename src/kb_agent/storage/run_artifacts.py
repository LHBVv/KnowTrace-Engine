"""Owned QA artifact lifecycle. Caller holds the activity gate and import_lock.

Historical access still performs the complete current-policy/evidence validation.
"""

import hashlib
import json

from kb_agent.network.process import ProcessStore
from kb_agent.network.snapshots import SnapshotStore
from kb_agent.storage.conversations import context_receipt
from kb_agent.storage.database import StorageError, checked_local_path, transaction
from kb_agent.storage.qa_runs import MAX_RUN_BYTES, RUN_ID, RunStore


def read_json(path, limit):
    with checked_local_path(path).open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _delete_runs(catalog, data_dir, identifiers):
    store = RunStore(data_dir / "app-runs")
    # Revoke the requested records before inspecting or removing descendants.
    affected = set(identifiers) | store.deleted_ids()
    for rid in affected:
        store.mark_deleted(rid)
    initially_revoked = set(affected)
    dependencies = {}
    root = checked_local_path(store.directory)
    if root.exists():
        for path in root.iterdir():
            checked_local_path(path)
            if path.suffix != ".json" or not RUN_ID.fullmatch(path.stem) or path.stem in affected:
                continue
            try:
                run, _ = read_json(path, MAX_RUN_BYTES)
            except (ValueError, UnicodeError):
                continue  # Unreadable legacy data cannot be a usable memory record.
            if type(run) is dict and "memory" in run:
                if run.get("request_id") != path.stem:
                    raise ValueError
                dependencies[path.stem] = set(context_receipt(run["memory"])["consulted_run_ids"])
    while True:
        more = {rid for rid, parents in dependencies.items() if parents & affected} - affected
        if not more:
            break
        affected.update(more)
    # Every dependent payload is revoked before any content is erased. A failed
    # cleanup keeps durable markers so resumption can finish it.
    for rid in affected - initially_revoked:
        store.mark_deleted(rid)
    for rid in sorted(affected):
        with transaction(catalog._connection):
            catalog._connection.execute("DELETE FROM feedback WHERE run_id=?", (rid,))
        store.remove_record(rid)
        ProcessStore(data_dir / "network/process").delete_run(rid)
        SnapshotStore(data_dir / "network/snapshots").delete_run(rid)
        with transaction(catalog._connection):
            catalog._connection.execute("DELETE FROM conversation_turns WHERE run_id=?", (rid,))


def delete_runs(catalog, data_dir, run_ids):
    try:
        _delete_runs(catalog, data_dir, set(run_ids))
    except Exception:
        raise StorageError("RUN_DELETE_FAILED") from None


def delete_run(catalog, data_dir, run_id):
    delete_runs(catalog, data_dir, [run_id])
    return {"deleted": True, "run_id": run_id}


def resume_conversation_deletions(catalog, data_dir):
    """Resume tombstones and removed conversations, including derived payloads."""
    rows = catalog._connection.execute(
        "SELECT t.run_id FROM conversation_turns t JOIN conversations c "
        "ON c.conversation_id=t.conversation_id WHERE c.deleted=1"
    ).fetchall()
    pending = {row[0] for row in rows} | RunStore(data_dir / "app-runs").deleted_ids()
    if pending:
        try:
            _delete_runs(catalog, data_dir, pending)
        except Exception:
            raise StorageError("RUN_DELETE_FAILED") from None
