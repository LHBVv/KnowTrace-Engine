"""Atomic storage under short Windows sharing conflicts; no generation retry."""

import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kb_agent.storage import qa_runs


def sharing_error(code):
    error = OSError("private platform detail")
    error.winerror = code
    return error


@pytest.mark.parametrize(
    "codes,success,count",
    [([32, 33], True, 3), ([32] * 20, False, 20), ([5], False, 1), ([112], False, 1)],
)
def test_replace_retries_only_sharing_errors_with_same_fsynced_file(
    tmp_path, monkeypatch, codes, success, count
):
    store = qa_runs.RunStore(tmp_path)
    run = dict(request_id="a" * 32, state="completed")
    real = qa_runs.os.replace
    calls, waits = [], []

    def replace(src, dst):
        calls.append((src, dst))
        if len(calls) <= len(codes):
            raise sharing_error(codes[len(calls) - 1])
        real(src, dst)

    monkeypatch.setattr(qa_runs.os, "replace", replace)
    monkeypatch.setattr(qa_runs.time, "sleep", waits.append)
    if success:
        store.save(run)
        assert store.load(run["request_id"]) == run
    else:
        with pytest.raises(qa_runs.RunStoreError, match="^RUN_STORAGE_FAILED$"):
            store.save(run)
    assert len(calls) == count and len(set(calls)) == 1
    assert all(delay == 0.025 for delay in waits) and len(waits) <= 19
    assert not list(tmp_path.glob("*.tmp"))


def test_distinct_stores_wait_for_reader_before_atomic_replace(tmp_path, monkeypatch):
    reader, writer = qa_runs.RunStore(tmp_path), qa_runs.RunStore(tmp_path)
    run = dict(request_id="a" * 32, state="old")
    writer.save(run)
    entered, release, replaced = threading.Event(), threading.Event(), threading.Event()
    real_load, real_replace = reader._load, qa_runs.os.replace

    def held_load(identifier):
        entered.set()
        assert release.wait(3)
        return real_load(identifier)

    def replace(src, dst):
        replaced.set()
        real_replace(src, dst)

    monkeypatch.setattr(reader, "_load", held_load)
    monkeypatch.setattr(qa_runs.os, "replace", replace)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(reader.load, run["request_id"])
        assert entered.wait(3)
        second = pool.submit(writer.save, {**run, "state": "new"})
        assert not replaced.wait(0.05)
        release.set()
        assert first.result()["state"] == "old"
        second.result()
    assert writer.load(run["request_id"])["state"] == "new"


@pytest.mark.parametrize("failure", ["oversize", "serialization", "replace"])
def test_failed_update_preserves_complete_old_record(tmp_path, monkeypatch, failure):
    store = qa_runs.RunStore(tmp_path)
    old = dict(request_id="b" * 32, state="old", text="自编旧记录")
    store.save(old)
    update = {**old, "state": "new"}
    if failure == "oversize":
        update["text"] = "字" * (qa_runs.MAX_RUN_BYTES // 3 + 1)
    elif failure == "serialization":
        update["invalid"] = object()
    else:

        def replace(*args):
            raise sharing_error(32)

        monkeypatch.setattr(qa_runs.os, "replace", replace)
        monkeypatch.setattr(qa_runs.time, "sleep", lambda seconds: None)
    with pytest.raises(qa_runs.RunStoreError, match="RUN_STORAGE_FAILED"):
        store.save(update)
    assert store.load(old["request_id"]) == old
    assert not list(tmp_path.glob("*.tmp"))
