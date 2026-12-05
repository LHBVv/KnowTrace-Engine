"""Owned QA deletion with synthetic content and no external I/O."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_m2_maintenance import legacy_feedback as save_feedback
from test_m2_maintenance import populate
from test_mixed_pipeline import no_external_io, pipe, run  # noqa: F401
from test_mixed_pipeline import rig as rig_fixture

from kb_agent.network.pages import PageSnapshot, extract
from kb_agent.network.process import ProcessStore
from kb_agent.network.snapshots import SnapshotStore
from kb_agent.storage.catalog import Catalog
from kb_agent.storage.database import StorageError
from kb_agent.storage.qa_runs import RunStore, RunStoreError
from kb_agent.storage.run_artifacts import delete_run

rig = rig_fixture

A, B = "a" * 32, "b" * 32


def bundle(data, identifier=A):
    store = RunStore(data / "app-runs")
    snapshots = SnapshotStore(data / "network/snapshots")
    control = SimpleNamespace(check=lambda: None)
    refs = []
    for suffix in ("selected", "unused"):
        raw = ("自编公开正文 " + suffix).encode()
        text, truncated, charset = extract(raw, "text/plain; charset=utf-8", "identity")
        url = "https://www.sse.com.cn/" + suffix
        refs.append(
            snapshots.save(
                identifier,
                PageSnapshot(
                    url,
                    url,
                    "2026-10-11T00:00:00+00:00",
                    "text/plain; charset=utf-8",
                    "identity",
                    charset,
                    text,
                    raw,
                    truncated,
                ),
                ("www.sse.com.cn",),
                control,
            )
        )
    record = dict(
        request_id=identifier,
        state="completed",
        question="自编问题",
        corpus_id="synthetic",
        mixed_session_id="c" * 32,
        agent_process=[],
        mixed_evidence={"source_mode": "local_first"},
        source={
            "run_id": identifier,
            "snapshot_id": refs[0].snapshot_id,
            "snapshot_sha256": refs[0].sha256,
        },
    )
    session = SimpleNamespace(
        check_current=lambda: None,
        run_id=identifier,
        history_dependencies=lambda: {
            "urls": ["https://www.sse.com.cn/unused"],
            "snapshots": refs,
        },
    )
    record["network_process"] = ProcessStore(data / "network/process").save(record, session)
    store.save(record)
    return store, record, refs


@pytest.fixture
def home(tmp_path):
    data = tmp_path / "home"
    populate(data, tmp_path)
    return data


def artifact_bytes(data):
    return {
        p.relative_to(data).as_posix(): p.read_bytes()
        for directory in ("app-runs", "network/snapshots", "network/process")
        for p in (data / directory).rglob("*")
        if p.is_file()
    }


def test_delete_removes_all_owned_artifacts_feedback_and_blocks_late_save(home):
    store, record, _ = bundle(home)
    _, other, _ = bundle(home, B)
    with Catalog(home) as catalog:
        save_feedback(catalog, A, "down", "自编反馈")
        assert delete_run(catalog, home, A) == {"deleted": True, "run_id": A}
        assert catalog._connection.execute("SELECT count(*) FROM feedback").fetchone()[0] == 0
        assert delete_run(catalog, home, A)["deleted"]
    with pytest.raises(RunStoreError, match="RUN_DELETED"):
        RunStore(store.directory).load(A)
    with pytest.raises(RunStoreError, match="RUN_STORAGE_FAILED"):
        RunStore(store.directory).save(record)
    assert store.load(B) == other
    assert not store._path(A).exists()
    assert not (home / "network/snapshots" / A).exists()
    assert not (home / "network/process" / (A + ".json")).exists()
    assert store._deletion_path(A).read_bytes() == b""


@pytest.mark.parametrize("stage", ["marker", "record", "process", "snapshots"])
def test_interrupted_delete_remains_denied_and_retry_completes(home, monkeypatch, stage):
    store, record, _ = bundle(home)
    cls, name = {
        "marker": (RunStore, "mark_deleted"),
        "record": (RunStore, "remove_record"),
        "process": (ProcessStore, "delete_run"),
        "snapshots": (SnapshotStore, "delete_run"),
    }[stage]
    with Catalog(home) as catalog:
        with monkeypatch.context() as patch:
            patch.setattr(cls, name, lambda *a: (_ for _ in ()).throw(OSError("private failure")))
            with pytest.raises(StorageError, match="RUN_DELETE_FAILED"):
                delete_run(catalog, home, A)
        if stage == "marker":
            assert store.load(A) == record
        else:
            with pytest.raises(RunStoreError, match="RUN_DELETED"):
                store.load(A)
        assert delete_run(catalog, home, A)["deleted"]
    assert set(artifact_bytes(home)) == {f"app-runs/.deleted/{A}.json"}


@pytest.mark.parametrize("failure", ["bad_id", "unexpected_snapshot", "damaged_record"])
def test_deletion_does_not_need_valid_answer_or_current_network_policy(home, failure):
    store, _, _ = bundle(home)
    with Catalog(home) as catalog:
        if failure == "bad_id":
            with pytest.raises(StorageError, match="RUN_DELETE_FAILED"):
                delete_run(catalog, home, "../outside")
            assert not store.is_deleted(A)
        elif failure == "unexpected_snapshot":
            sentinel = home / "network/snapshots" / A / "keep.txt"
            sentinel.write_text("not an owned snapshot")
            with pytest.raises(StorageError, match="RUN_DELETE_FAILED"):
                delete_run(catalog, home, A)
            assert sentinel.exists() and store.is_deleted(A)
        else:
            store._path(A).write_bytes(b"broken")
            assert delete_run(catalog, home, A)["deleted"]


@pytest.mark.parametrize("revoke", [False, True])
def test_real_mixed_qa_history_uses_current_policy_and_owned_deletion(rig, revoke):
    from kb_agent.network.policy import NetworkPolicy
    from kb_agent.qa.pipeline import PipelineError

    item = rig()
    item.pipeline.store = RunStore(item.settings.data_dir / "app-runs")
    answer = run(item)
    identifier = item.control.identifier
    process = item.pipeline.process(identifier)
    assert process["steps"][0]["result"]["unverified_clues"]
    assert process["steps"][2]["action"]["tool"] == "review_web"
    assert process["steps"][2]["result"]["verdict"] == "supported"
    item.worker.close()
    if revoke:
        item.network.configure(item.network.state()["revision"], NetworkPolicy())
    if revoke:
        with pytest.raises(PipelineError, match="WEB_ACCESS_BLOCKED"):
            item.pipeline.result(identifier)
    else:
        assert item.pipeline.result(identifier) == answer
        assert item.pipeline.process(identifier) == process
    with Catalog(item.settings.data_dir) as catalog:
        delete_run(catalog, item.settings.data_dir, identifier)
    for action in (item.pipeline.result, item.pipeline.trace, item.pipeline.process):
        with pytest.raises(RunStoreError, match="RUN_DELETED"):
            action(identifier)


def test_retry_of_failed_marker_fsync_requires_sync_before_cleanup(home, monkeypatch):
    from kb_agent.storage import qa_runs

    store, _, _ = bundle(home)
    calls = []
    real = qa_runs.os.fsync

    def sync(fd):
        calls.append(fd)
        if len(calls) == 1:
            raise OSError("synthetic fsync failure")
        real(fd)

    monkeypatch.setattr(qa_runs.os, "fsync", sync)
    with Catalog(home) as catalog:
        with pytest.raises(StorageError, match="RUN_DELETE_FAILED"):
            delete_run(catalog, home, A)
        assert store.is_deleted(A) and store._path(A).exists()
        assert delete_run(catalog, home, A)["deleted"]
    assert len(calls) == 2 and not store._path(A).exists()
