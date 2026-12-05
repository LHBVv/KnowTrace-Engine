"""Startup settlement of runs a crashed process left in ``started``; synthetic records only."""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_library import until
from test_qa_tasks import application
from test_qa_tasks import pipe as pipe_fixture

from kb_agent.storage.qa_runs import RunStore, RunStoreError

pipe = pipe_fixture

A, B, C, D = "a" * 32, "b" * 32, "c" * 32, "d" * 32


def record(identifier, state, **extra):
    trace = [dict(stage="retrieval", elapsed_ms=1)]
    return dict(request_id=identifier, state=state, trace=trace, **extra)


def test_started_records_become_failed_and_everything_else_is_left_alone(tmp_path):
    store = RunStore(tmp_path / "app-runs")
    store.save(record(A, "started"))
    store.save(record(B, "completed", answer={"claims": []}))
    store.save(record(C, "started"))
    store.mark_deleted(C)  # A deleted run stays denied even though its body says started.
    damaged = tmp_path / "app-runs" / (D + ".json")
    damaged.write_bytes(b"{not json")
    (tmp_path / "app-runs" / "notes.txt").write_text("ignored", encoding="utf-8")

    assert store.settle_interrupted() == 1

    settled = store.load(A)
    assert settled["state"] == "failed"
    assert settled["error_code"] == "QA_INTERRUPTED"
    assert settled["failed_stage"] == "interrupted"
    assert settled["trace"] == [dict(stage="retrieval", elapsed_ms=1)]
    assert store.load(B) == record(B, "completed", answer={"claims": []})
    with pytest.raises(RunStoreError, match="RUN_DELETED"):
        store.load(C)
    assert damaged.read_bytes() == b"{not json"
    assert store.settle_interrupted() == 0


def test_missing_directory_and_invalid_code_are_handled(tmp_path):
    store = RunStore(tmp_path / "absent")
    assert store.settle_interrupted() == 0
    assert not (tmp_path / "absent").exists()
    with pytest.raises(RunStoreError, match="RUN_STORAGE_FAILED"):
        RunStore(tmp_path / "app-runs").settle_interrupted("bad code")


def test_service_start_settles_interrupted_runs_before_it_is_ready(pipe):
    settings, _ = pipe
    store = RunStore(settings.data_dir / "app-runs")
    store.save(record(A, "started", question="自编问题", corpus="library"))
    app, _, _, _ = application(pipe, store=store)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        until(lambda: client.get("/ready").status_code == 200)
        settled = store.load(A)
    assert settled["state"] == "failed" and settled["error_code"] == "QA_INTERRUPTED"
    assert settled["question"] == "自编问题"
