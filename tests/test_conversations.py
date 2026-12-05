"""Synthetic conversation lifecycle, migration and durable revocation."""

import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.network.process import ProcessStore
from kb_agent.network.snapshots import SnapshotStore
from kb_agent.storage.catalog import Catalog
from kb_agent.storage.conversations import ConversationStore
from kb_agent.storage.database import MIGRATIONS, StorageError, open_database
from kb_agent.storage.qa_runs import RunStore
from kb_agent.storage.run_artifacts import delete_run, resume_conversation_deletions


@pytest.fixture
def data(tmp_path):
    path = tmp_path / "data"
    open_database(path, initialize=True).close()
    return path


def add(store, conversation, run_id=None):
    run_id = run_id or uuid4().hex
    assert store.append(
        conversation["conversation_id"],
        generation=conversation["generation"],
        revision=conversation["revision"],
        run_id=run_id,
    )
    return run_id


def save_run(data, identifier):
    RunStore(data / "app-runs").save(
        dict(request_id=identifier, state="completed", question="自编问题", response={})
    )


def test_reopen_scope_pagination_and_stable_runs(data):
    with ConversationStore(data) as store:
        first = store.create("讨论甲", project_scope="甲", topic="对象甲", constraints="只谈版本甲")
        second = store.create("讨论乙", project_scope="乙")
        ids = [add(store, first) for _ in range(3)]
        assert [r["conversation_id"] for r in store.list(project_scope="甲")] == [
            first["conversation_id"]
        ]
        assert store.turns(second["conversation_id"]) == []
    with ConversationStore(data) as store:
        assert store.get(first["conversation_id"])["constraints"] == "只谈版本甲"
        recent = store.turns(first["conversation_id"], limit=2)
        assert [r["run_id"] for r in recent] == ids[1:]
        assert (
            store.turns(first["conversation_id"], before=recent[0]["sequence"])[0]["run_id"]
            == ids[0]
        )
        add(store, first, ids[0])  # Idempotent completion delivery.
        assert len(store.turns(first["conversation_id"])) == 3
        with pytest.raises(StorageError, match="CONVERSATION_CONFLICT"):
            add(store, second, ids[0])


def test_clear_and_context_update_reject_late_results(data):
    with ConversationStore(data) as store:
        old = store.create("讨论", topic="原对象", constraints="旧约束")
        add(store, old)
        new = store.clear(old["conversation_id"], old["revision"])
        assert new["topic"] == new["constraints"] == ""
        assert store.turns(old["conversation_id"]) == []
        assert not store.append(
            old["conversation_id"],
            generation=old["generation"],
            revision=old["revision"],
            run_id=uuid4().hex,
        )
        with pytest.raises(StorageError, match="CONVERSATION_CHANGED"):
            store.clear(old["conversation_id"], old["revision"])
        edited = store.update(
            new["conversation_id"],
            new["revision"],
            title="新标题",
            topic="新对象",
            constraints="新约束",
        )
        assert not store.append(
            new["conversation_id"],
            generation=new["generation"],
            revision=new["revision"],
            run_id=uuid4().hex,
        )
        add(store, edited)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"title": " "},
        {"title": "x" * 121},
        {"title": "x", "topic": "x" * 201},
        {"title": "x", "constraints": "\x00"},
        {"title": []},
        {"title": "x", "project_scope": "x" * 121},
    ],
)
def test_invalid_metadata_cannot_create_conversation(data, kwargs):
    with ConversationStore(data) as store:
        with pytest.raises(StorageError, match="CONVERSATION_INVALID"):
            store.create(**kwargs)
        assert store.list() == []


def test_delete_revokes_before_cleanup_and_can_resume(data):
    with ConversationStore(data) as store:
        old = store.create(
            "秘密自编标题", project_scope="自编范围", topic="自编对象", constraints="自编约束"
        )
        rid = add(store, old)
        save_run(data, rid)
        assert store.delete(old["conversation_id"], old["revision"]) == [rid]
        assert store.delete(old["conversation_id"], old["revision"]) == [rid]
        assert store.list() == []
        with pytest.raises(StorageError, match="CONVERSATION_NOT_FOUND"):
            store.turns(old["conversation_id"])
        assert not store.append(
            old["conversation_id"], generation=0, revision=0, run_id=uuid4().hex
        )
        row = dict(store.connection.execute("SELECT * FROM conversations").fetchone())
        assert all(row[k] == "" for k in ("title", "project_scope", "topic", "constraints_text"))
    with Catalog(data) as catalog:
        resume_conversation_deletions(catalog, data)
    assert RunStore(data / "app-runs").is_deleted(rid)
    assert not (data / "app-runs" / (rid + ".json")).exists()
    with ConversationStore(data) as store:
        assert store.delete(old["conversation_id"], old["revision"]) == []


def test_independent_run_deletion_removes_memory_reference(data):
    with ConversationStore(data) as store:
        c = store.create("自编讨论")
        rid = add(store, c)
    with Catalog(data) as catalog:
        delete_run(catalog, data, rid)
    with ConversationStore(data) as store:
        assert store.turns(c["conversation_id"]) == []


@pytest.mark.parametrize(
    "owner,method",
    [(RunStore, "remove_record"), (ProcessStore, "delete_run"), (SnapshotStore, "delete_run")],
)
def test_interrupted_deletion_retains_reference_until_all_artifacts_removed(
    data, monkeypatch, owner, method
):
    with ConversationStore(data) as store:
        c = store.create("自编讨论")
        rid = add(store, c)
        save_run(data, rid)
        store.delete(c["conversation_id"], c["revision"])
    original = getattr(owner, method)

    def fail(*args):
        raise OSError("synthetic interrupted cleanup")

    monkeypatch.setattr(owner, method, fail)
    with Catalog(data) as catalog:
        with pytest.raises(StorageError, match="RUN_DELETE_FAILED"):
            resume_conversation_deletions(catalog, data)
    with ConversationStore(data) as store:
        assert store.delete(c["conversation_id"], c["revision"]) == [rid]
    assert RunStore(data / "app-runs").is_deleted(rid)
    monkeypatch.setattr(owner, method, original)
    with Catalog(data) as catalog:
        resume_conversation_deletions(catalog, data)
    with ConversationStore(data) as store:
        assert store.delete(c["conversation_id"], c["revision"]) == []


def test_upgrade_v6_backs_up_and_preserves_existing_tables(tmp_path):
    data = tmp_path / "data"
    path = data / "storage/metadata.sqlite3"
    path.parent.mkdir(parents=True)
    with closing(sqlite3.connect(path)) as db, db:
        for version, statements in MIGRATIONS[:6]:
            for statement in statements:
                db.execute(statement)
            db.execute("INSERT INTO schema_version VALUES (?, 'synthetic')", (version,))
        db.execute(
            "INSERT INTO feedback VALUES (?, ?, 'up', '自编反馈', 1)", (uuid4().hex, uuid4().hex)
        )
    with pytest.raises(StorageError, match="STORAGE_MIGRATION_REQUIRED"):
        ConversationStore(data)
    open_database(data, initialize=True).close()
    with ConversationStore(data) as store:
        assert store.list() == []
        assert store.connection.execute("SELECT note FROM feedback").fetchone()[0] == "自编反馈"
    backups = list((data / "storage/backups").glob("metadata-v6-*.sqlite3"))
    assert len(backups) == 1
    with closing(sqlite3.connect(backups[0])) as db:
        assert db.execute("SELECT max(version) FROM schema_version").fetchone()[0] == 6
