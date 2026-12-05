"""Recover accepted import mutations and preserve their identities across restarts."""

import json
from contextlib import contextmanager

import pytest
from test_grpc_imports import KB, WS, document, submit

from kb_agent.config import LocalSettings
from kb_agent.grpc_service import imports as queue_module
from kb_agent.grpc_service.errors import EngineFailure
from kb_agent.grpc_service.imports import ImportQueue
from kb_agent.management.library import LibraryService


@pytest.fixture
def open_queue(tmp_path, monkeypatch):
    # Keep jobs at the point of acknowledgment so every restart sees the same durable state.
    monkeypatch.setattr(ImportQueue, "_loop", lambda queue: queue._closing.wait())
    settings = LocalSettings(
        data_dir=tmp_path / "library",
        grpc_workspace_id=WS,
        grpc_knowledge_base_id=KB,
    )

    @contextmanager
    def launch():
        library = LibraryService(settings)
        queue = ImportQueue(settings, library)
        try:
            library.initialize()
            queue.start()
            yield queue
        finally:
            queue.close()
            library.close(close_retrieval=False)

    return launch


def test_restart_after_job_commit_recovers_submission_and_version_guard(open_queue):
    file = document(content=b"self-authored inventory 101")
    request = submit("accepted", [file])
    with open_queue() as queue:
        job_id = queue.submit(request)["job_id"]
        root = queue.root
    # Simulate a process stopping after committing the job, before either derived index was saved.
    (key,) = (root / "keys").glob("*.json")
    (version,) = (root / "versions").glob("*.json")
    key.unlink()
    version.unlink()
    with open_queue() as queue:
        assert queue.submit(request)["job_id"] == job_id
        changed = document(content=b"distinct inventory 102")
        with pytest.raises(EngineFailure, match="IMPORT_VERSION_CONFLICT"):
            queue.submit(submit("different-key", [changed]))
        assert [path.stem for path in (root / "jobs").glob("*.json")] == [job_id]
        assert (root / "staged" / job_id / "1").read_bytes() == file.content


def test_restart_discards_interrupted_upload_but_preserves_accepted_bytes(open_queue):
    file = document(content=b"accepted document stays available")
    with open_queue() as queue:
        job_id = queue.submit(submit("accepted", [file]))["job_id"]
        root = queue.root
    uploads = root / "uploads"
    uploads.mkdir(exist_ok=True)
    part = uploads / "import-o4n_2p2s.part"
    part.write_bytes(b"partially received upload")
    with open_queue() as queue:
        assert not part.exists()
        assert [path.stem for path in (root / "jobs").glob("*.json")] == [job_id]
        assert (root / "staged" / job_id / "1").read_bytes() == file.content


def test_restart_removes_uncommitted_staging_and_only_queue_owned_temp_files(open_queue):
    file = document(content=b"accepted source")
    with open_queue() as queue:
        root = queue.root
        job_id = queue.submit(submit("accepted", [file]))["job_id"]

    orphan = root / "staged" / ("a" * 32)
    orphan.mkdir()
    (orphan / "1").write_bytes(b"interrupted before job commit")
    manual = root / "staged" / "manual"
    manual.mkdir()
    preserved = [manual / "1"]
    interrupted = []
    for directory in ("jobs", "keys", "versions"):
        (committed,) = (root / directory).glob("*.json")
        interrupted.append(committed.with_suffix(f".json.{'b' * 32}.tmp"))
        preserved.extend(
            (
                committed.with_suffix(".json.notes.tmp"),
                committed.with_name(f"notes.json.{'b' * 32}.tmp"),
            )
        )
    for path in interrupted:
        path.write_bytes(b"unfinished json")
    for path in preserved:
        path.write_bytes(b"keep")

    with open_queue() as queue:
        assert not orphan.exists()
        assert not any(path.exists() for path in interrupted)
        assert all(path.read_bytes() == b"keep" for path in preserved)
        assert queue.load(job_id)["submit_request_id"] == "accepted"
        assert (root / "staged" / job_id / "1").read_bytes() == file.content


def test_submit_recovers_without_restart_after_derived_key_write_error(open_queue, monkeypatch):
    request = submit("keep-job", [document(content=b"original")])
    with open_queue() as queue:
        keys = queue.root / "keys"
        write = queue_module._write
        with monkeypatch.context() as fault:

            def fail_key_write(path, value):
                if path.parent == keys:
                    raise OSError("injected key write error")
                write(path, value)

            fault.setattr(queue_module, "_write", fail_key_write)
            with pytest.raises(EngineFailure, match="ENGINE_NOT_READY"):
                queue.submit(request)

        (committed,) = (queue.root / "jobs").glob("*.json")
        assert not list(keys.glob("*.json"))
        changed = submit("new-key", [document(content=b"changed")])
        with pytest.raises(EngineFailure, match="IMPORT_VERSION_CONFLICT"):
            queue.submit(changed)
        assert queue.submit(request)["job_id"] == committed.stem
        (repaired,) = keys.glob("*.json")
        assert json.loads(repaired.read_bytes()) == {"job_id": committed.stem}
        assert list((queue.root / "jobs").glob("*.json")) == [committed]


@pytest.mark.parametrize(
    ("directory", "field", "wrong_value"),
    [("keys", "job_id", "f" * 32), ("versions", "content_sha256", "f" * 64)],
)
def test_restart_refuses_conflicting_derived_identity(open_queue, directory, field, wrong_value):
    with open_queue() as queue:
        queue.submit(submit("accepted"))
        (path,) = (queue.root / directory).glob("*.json")
    data = json.loads(path.read_bytes())
    data[field] = wrong_value
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(EngineFailure, match="ENGINE_NOT_READY"), open_queue():
        pytest.fail("Conflicting mutation identity must not reach readiness")


def test_old_submit_and_control_requests_keep_their_rpc_and_target_on_restart(open_queue):
    first, second = submit("submit-one"), submit("submit-two", [document(2)])
    with open_queue() as queue:
        one = queue.submit(first)["job_id"]
        two = queue.submit(second)["job_id"]
        queue.stop("stop-one", one)
        queue.resume("resume-one", one)
        queue.stop("stop-two", two)
        record_path = queue.root / "jobs" / f"{one}.json"
    # A pre-streaming submit had no explicit method or scope in its job record.
    old = json.loads(record_path.read_bytes())
    for field in ("submit_method", "workspace_id", "knowledge_base_id"):
        old.pop(field, None)
    record_path.write_text(json.dumps(old), encoding="utf-8")
    with open_queue() as queue:
        assert queue.submit(first)["job_id"] == one
        assert queue.stop("stop-one", one)["phase"] == "queued"
        assert queue.resume("resume-one", one)["phase"] == "queued"
        conflicts = [
            (queue.stop, ("submit-one", one)),
            (queue.submit, (submit("resume-one"),)),
            (queue.resume, ("stop-one", one)),
            (queue.stop, ("stop-one", two)),
            (queue.resume, ("resume-one", "f" * 32)),
        ]
        for method, arguments in conflicts:
            with pytest.raises(EngineFailure, match="REQUEST_ID_CONFLICT"):
                method(*arguments)
        assert queue.load(one)["phase"] == "queued"
        assert queue.load(two)["phase"] == "stopped"
