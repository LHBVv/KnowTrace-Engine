"""Import RPCs: the durable queue over a stand-in library runner (#22). Self-made files only."""

import hashlib
import json
import threading
import time

import grpc
import pytest

from kb_agent.config import LocalSettings
from kb_agent.grpc_service import imports as queue_module
from kb_agent.grpc_service.errors import EngineFailure
from kb_agent.grpc_service.imports import ImportQueue, safe_filename
from kb_agent.grpc_service.servicer import EngineServicer
from kb_agent.management.library import LibraryService
from kb_agent.storage.catalog import Catalog
from kb_agent.storage.database import transaction
from kb_agent.storage.import_jobs import ImportJobs, import_lock
from knowtrace.engine.v1 import engine_pb2

WS, KB = "ws-test", "kb-test"
TEXT = "自编导入内容".encode()
PB = engine_pb2


class Embedder:
    fingerprint = dict(model="fake")


def document(index=1, *, content=TEXT, filename="a.txt", media="text/plain", digest=None, **extra):
    values = dict(
        document_id=f"doc-{index}",
        version="v1",
        filename=filename,
        media_type=media,
        content_sha256=digest or hashlib.sha256(content).hexdigest(),
    )
    if "source_ref" in extra:
        return PB.ImportDocument(**values, source_ref=extra["source_ref"])
    return PB.ImportDocument(**values, content=content)


def submit(request_id="r-1", documents=None):
    return PB.SubmitImportRequest(
        request_id=request_id,
        workspace_id=WS,
        knowledge_base_id=KB,
        documents=documents if documents is not None else [document()],
    )


class Runner:
    """Stands in for ImportRunner: settles the library job as the test says."""

    def __init__(self):
        self.outcome = "succeeded"
        self.release = threading.Event()
        self.release.set()
        self.started = []
        self.settings = None

    def __call__(self, operation, job_id, *, check):
        self.started.append(job_id)
        while not self.release.wait(0.01):
            check()
        with import_lock(self.settings.data_dir), Catalog(self.settings.data_dir) as catalog:
            connection = catalog._connection
            state = "succeeded" if self.outcome == "succeeded" else "retryable_failed"
            # One transaction, as ImportJobs.finish: a reader never sees the job done
            # while its items still wait.
            with transaction(connection):
                connection.execute(
                    "UPDATE import_jobs SET state=?, attempts=attempts+1 WHERE job_id=?",
                    (self.outcome, job_id),
                )
                connection.execute(
                    "UPDATE import_items SET state=?, stage='done' WHERE job_id=?",
                    (state, job_id),
                )
        return {}


@pytest.fixture
def engine(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "kb_agent.retrieval.embedding.create_embedding", lambda settings: Embedder()
    )
    root = tmp_path / "inbox"
    root.mkdir()
    settings = LocalSettings(
        data_dir=tmp_path / "home",
        grpc_workspace_id=WS,
        grpc_knowledge_base_id=KB,
        grpc_import_root=root,
    )
    runner = Runner()
    runner.settings = settings
    library = LibraryService(settings, operation_runner=runner)
    library.initialize()
    queue = ImportQueue(settings, library, poll_seconds=0.01)
    queue.start()
    yield queue, runner, root
    runner.release.set()
    queue.close()
    library.close(close_retrieval=False)


def settled(queue, job_id, *states, seconds=5):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        message = queue.message(queue.load(job_id))
        if message.state in states:
            return message
        time.sleep(0.01)
    raise AssertionError(queue.message(queue.load(job_id)))


def failure(action):
    with pytest.raises(EngineFailure) as caught:
        action()
    return caught.value.code


def test_a_submission_runs_to_success_and_keeps_the_callers_document_id(engine):
    queue, runner, _ = engine
    job = queue.submit(submit())
    message = settled(queue, job["job_id"], PB.IMPORT_STATE_SUCCEEDED)
    assert message.attempt == 1 and not message.can_resume
    assert message.files[0].state == PB.IMPORT_FILE_STATE_SUCCEEDED
    assert message.files[0].document_id == "doc-1" and message.files[0].completed
    time.sleep(0.05)
    assert list(queue.documents().values()) == ["doc-1"]
    assert not queue.busy()


def test_get_import_waits_for_mapping_publication_while_documents_is_reading(engine, monkeypatch):
    queue, _, _ = engine
    first_published = threading.Event()
    ready_to_publish = threading.Event()
    reading_mapping = threading.Event()
    writer_observed = threading.Event()
    writer_blocked = threading.Event()
    remember = queue._remember_documents

    def gated_remember(job):
        if job["submit_request_id"] == "first":
            remember(job)
            first_published.set()
        else:
            ready_to_publish.set()
            assert reading_mapping.wait(5)
            remember(job)

    monkeypatch.setattr(queue, "_remember_documents", gated_remember)
    queue.submit(submit("first"))
    assert first_published.wait(5)
    newer = document()
    newer.version = "v2"
    job_id = queue.submit(submit("second", [newer]))["job_id"]
    assert ready_to_publish.wait(5)
    old_read, old_write, lock = queue_module._read, queue_module._write, queue._lock
    mapping = next((queue.root / "documents").glob("*.json"))

    class ObserveWriter:
        def __enter__(self):
            if reading_mapping.is_set() and threading.current_thread() is queue._thread:
                if lock.acquire(blocking=False):
                    lock.release()
                else:
                    writer_blocked.set()
                    writer_observed.set()
            return lock.__enter__()

        def __exit__(self, *exc):
            return lock.__exit__(*exc)

    def read(path):
        if path != mapping or reading_mapping.is_set():
            return old_read(path)
        with path.open(encoding="utf-8") as stream:
            reading_mapping.set()
            assert writer_observed.wait(5)
            assert writer_blocked.is_set(), "writer reached the mapping while its reader was open"
            return json.load(stream)

    def write(path, value):
        if path == mapping:
            writer_observed.set()  # Also wakes the test if the writer bypasses the lock.
        return old_write(path, value)

    monkeypatch.setattr(queue, "_lock", ObserveWriter())
    monkeypatch.setattr(queue_module, "_read", read)
    monkeypatch.setattr(queue_module, "_write", write)
    servicer = EngineServicer(None, workspace_id=WS, knowledge_base_id=KB, imports=queue)
    request = PB.GetImportRequest(request_id="read", workspace_id=WS, job_id=job_id)
    try:
        assert queue.busy()
        assert servicer.GetImport(request, Context()).job.state == PB.IMPORT_STATE_INDEXING
        assert queue.documents() == {mapping.stem: newer.document_id}
    finally:
        reading_mapping.set()
    settled(queue, job_id, PB.IMPORT_STATE_SUCCEEDED)
    assert servicer.GetImport(request, Context()).job.state == PB.IMPORT_STATE_SUCCEEDED
    assert old_read(mapping) == {"document_id": newer.document_id, "version": "v2"}
    assert queue.documents() == {mapping.stem: newer.document_id}


def test_retrying_a_submission_returns_the_same_job_and_never_a_second_one(engine):
    queue, runner, _ = engine
    first = queue.submit(submit())
    second = queue.submit(submit())
    assert first["job_id"] == second["job_id"]
    settled(queue, first["job_id"], PB.IMPORT_STATE_SUCCEEDED)
    assert len(runner.started) == 1


def test_the_same_request_id_with_another_payload_is_refused(engine):
    queue, _, _ = engine
    queue.submit(submit())
    other = submit(documents=[document(2)])
    assert failure(lambda: queue.submit(other)) == "REQUEST_ID_CONFLICT"


def test_a_version_cannot_change_its_content(engine):
    queue, _, _ = engine
    queue.submit(submit())
    changed = document(content=b"other")
    assert failure(lambda: queue.submit(submit("r-2", [changed]))) == "IMPORT_VERSION_CONFLICT"


def test_bad_requests_are_refused_before_a_job_exists(engine):
    queue, _, _ = engine
    assert failure(lambda: queue.submit(submit(documents=[]))) == "IMPORT_REQUEST_INVALID"
    bad = document(filename="../a.txt")
    assert failure(lambda: queue.submit(submit(documents=[bad]))) == "IMPORT_REQUEST_INVALID"
    bad = document(digest="ABC")
    assert failure(lambda: queue.submit(submit(documents=[bad]))) == "IMPORT_REQUEST_INVALID"
    twice = [document(), document()]
    assert failure(lambda: queue.submit(submit(documents=twice))) == "IMPORT_REQUEST_INVALID"


def test_a_request_over_the_cap_is_refused(engine, monkeypatch):
    queue, _, _ = engine
    monkeypatch.setattr(queue_module, "MAX_REQUEST_BYTES", 10)
    assert failure(lambda: queue.submit(submit())) == "IMPORT_REQUEST_TOO_LARGE"


def test_a_bad_file_fails_alone_and_the_rest_of_the_job_runs(engine):
    queue, _, _ = engine
    wrong_type = document(2, filename="a.exe", media="application/octet-stream")
    wrong_hash = document(3, digest="0" * 64)
    job = queue.submit(submit(documents=[document(), wrong_type, wrong_hash]))
    message = settled(queue, job["job_id"], PB.IMPORT_STATE_SUCCEEDED)
    states = [(f.state, f.error.code) for f in message.files]
    assert states == [
        (PB.IMPORT_FILE_STATE_SUCCEEDED, ""),
        (PB.IMPORT_FILE_STATE_PERMANENT_FAILED, "IMPORT_FORMAT_UNSUPPORTED"),
        (PB.IMPORT_FILE_STATE_PERMANENT_FAILED, "IMPORT_CONTENT_MISMATCH"),
    ]


def test_a_job_with_no_usable_file_completes_with_errors(engine):
    queue, runner, _ = engine
    job = queue.submit(submit(documents=[document(digest="0" * 64)]))
    settled(queue, job["job_id"], PB.IMPORT_STATE_COMPLETED_WITH_ERRORS)
    assert runner.started == []


def test_source_ref_stays_inside_the_import_root(engine):
    queue, _, root = engine
    (root / "a.txt").write_bytes(TEXT)
    job = queue.submit(submit(documents=[document(source_ref="a.txt")]))
    settled(queue, job["job_id"], PB.IMPORT_STATE_SUCCEEDED)
    for reference in ("../a.txt", "/etc/passwd", "C:/a.txt", "x/../a.txt", "aux.txt"):
        bad = submit("r-bad", [document(2, source_ref=reference)])
        assert failure(lambda bad=bad: queue.submit(bad)) == "IMPORT_REQUEST_INVALID"


def test_a_missing_source_fails_that_file(engine):
    queue, _, _ = engine
    job = queue.submit(submit(documents=[document(source_ref="missing.txt")]))
    message = settled(queue, job["job_id"], PB.IMPORT_STATE_COMPLETED_WITH_ERRORS)
    assert message.files[0].error.code == "IMPORT_SOURCE_UNAVAILABLE"


def test_jobs_run_in_order_one_at_a_time(engine):
    queue, runner, _ = engine
    runner.release.clear()
    first = queue.submit(submit("r-1", [document(1)]))
    second = queue.submit(submit("r-2", [document(2)]))
    settled(queue, first["job_id"], PB.IMPORT_STATE_QUEUED, PB.IMPORT_STATE_RUNNING)
    assert queue.message(queue.load(second["job_id"])).state == PB.IMPORT_STATE_QUEUED
    assert queue.message(queue.load(second["job_id"])).attempt == 0
    runner.release.set()
    settled(queue, second["job_id"], PB.IMPORT_STATE_SUCCEEDED)
    assert len(runner.started) == 2


def test_stopping_a_queued_job_settles_at_once_and_resume_requeues_it(engine):
    queue, runner, _ = engine
    runner.release.clear()
    queue.submit(submit("r-1", [document(1)]))
    job = queue.submit(submit("r-2", [document(2)]))
    queue.stop("s-1", job["job_id"])
    message = queue.message(queue.load(job["job_id"]))
    assert message.state == PB.IMPORT_STATE_RETRYABLE_FAILED
    assert message.error.code == "IMPORT_CANCELLED" and message.can_resume
    assert message.attempt == 0 and message.files[0].state == PB.IMPORT_FILE_STATE_PENDING
    runner.release.set()
    queue.resume("u-1", job["job_id"])
    queue.resume("u-1", job["job_id"])  # A replay schedules nothing more.
    settled(queue, job["job_id"], PB.IMPORT_STATE_SUCCEEDED)


def test_stopping_a_running_job_ends_it_retryable(engine):
    queue, runner, _ = engine
    runner.release.clear()
    job = queue.submit(submit())
    deadline = time.monotonic() + 5
    while not runner.started and time.monotonic() < deadline:
        time.sleep(0.01)
    queue.stop("s-1", job["job_id"])
    message = settled(queue, job["job_id"], PB.IMPORT_STATE_RETRYABLE_FAILED)
    assert message.error.code == "IMPORT_CANCELLED" and message.can_resume


def test_resume_after_stop_waits_for_the_previous_worker_to_finish(engine, monkeypatch):
    queue, runner, _ = engine
    started = threading.Event()
    restoring = threading.Event()
    release = threading.Event()

    def run(operation, job_id, *, check):
        if not started.is_set():
            with import_lock(queue.settings.data_dir), Catalog(queue.settings.data_dir) as catalog:
                jobs = ImportJobs(catalog)
                jobs.claim(job_id, json.loads(jobs.job(job_id)["spec_json"]))
            started.set()
            while not release.wait(0.01):
                check()
        return runner(operation, job_id, check=check)

    class Retrieval:
        def pause(self):
            pass

        def start(self):
            restoring.set()
            assert release.wait(5)

    monkeypatch.setattr(queue.library, "_retrieval", Retrieval())
    monkeypatch.setattr(queue.library, "_run_operation", run)
    try:
        job_id = queue.submit(submit())["job_id"]
        assert started.wait(5)
        queue.stop("stop-1", job_id)
        assert restoring.wait(5)
        job = queue.load(job_id)
        assert queue._status(job)["error_code"] == "IMPORT_CANCELLED"
        assert not queue.message(job).can_resume
        assert failure(lambda: queue.resume("resume-1", job_id)) == "IMPORT_NOT_RESUMABLE"
    finally:
        release.set()
    cancelled = settled(queue, job_id, PB.IMPORT_STATE_RETRYABLE_FAILED)
    assert cancelled.can_resume and cancelled.error.code == "IMPORT_CANCELLED"
    assert cancelled.attempt == 1
    assert queue.resume("resume-1", job_id)["phase"] == "queued"
    queue.resume("resume-1", job_id)
    assert settled(queue, job_id, PB.IMPORT_STATE_SUCCEEDED).attempt == 2


def test_stop_during_library_job_creation_is_not_lost(engine, monkeypatch):
    queue, runner, _ = engine
    prepared = threading.Event()
    publish = threading.Event()
    create = queue._create_library_job

    def wait_before_publishing(job):
        usable = create(job)
        prepared.set()
        assert publish.wait(5)
        return usable

    monkeypatch.setattr(queue, "_create_library_job", wait_before_publishing)
    runner.release.clear()
    try:
        job_id = queue.submit(submit())["job_id"]
        assert prepared.wait(5)
        assert queue.stop("stop-1", job_id)["stop_requested"]
        publish.set()
        message = settled(queue, job_id, PB.IMPORT_STATE_RETRYABLE_FAILED)
        assert message.error.code == "IMPORT_CANCELLED" and message.can_resume
        assert queue.load(job_id)["stop_requests"] == ["stop-1"]
    finally:
        publish.set()
        runner.release.set()


def test_a_finished_job_is_not_stopped_or_resumed(engine):
    queue, _, _ = engine
    job = queue.submit(submit())
    settled(queue, job["job_id"], PB.IMPORT_STATE_SUCCEEDED)
    queue.stop("s-1", job["job_id"])
    message = queue.message(queue.load(job["job_id"]))
    assert message.state == PB.IMPORT_STATE_SUCCEEDED and not message.stop_requested
    assert failure(lambda: queue.resume("u-1", job["job_id"])) == "IMPORT_NOT_RESUMABLE"


def test_a_job_left_running_by_a_dead_process_settles_as_interrupted(engine):
    queue, runner, _ = engine
    job = queue.submit(submit())
    settled(queue, job["job_id"], PB.IMPORT_STATE_SUCCEEDED)
    record = queue.load(job["job_id"])
    with Catalog(queue.settings.data_dir) as catalog:
        catalog._connection.execute(
            "UPDATE import_jobs SET state='running' WHERE job_id=?", (record["library_job"],)
        )
    record["phase"] = "running"
    queue._save(record)
    queue._recover()
    message = queue.message(queue.load(job["job_id"]))
    assert message.state == PB.IMPORT_STATE_RETRYABLE_FAILED
    assert message.error.code == "IMPORT_INTERRUPTED" and message.can_resume


def test_an_unknown_job_is_not_found(engine):
    queue, _, _ = engine
    assert failure(lambda: queue.load("0" * 32)) == "IMPORT_NOT_FOUND"
    assert failure(lambda: queue.load("../x")) == "IMPORT_NOT_FOUND"


def test_file_names_with_paths_or_reserved_names_are_refused():
    assert safe_filename("年报 2025.pdf") == "年报 2025.pdf"
    for name in ("", "a/b.pdf", "a\\b.pdf", "..", "con.txt", "a\x01.pdf", "C:name.txt", "file."):
        assert safe_filename(name) is None


class Context:
    def __init__(self):
        self.status = None

    def abort_with_status(self, status):
        self.status = status
        raise grpc.RpcError(status.code)


def test_the_service_checks_scope_and_answers_unimplemented_without_a_queue(engine):
    queue, _, _ = engine
    servicer = EngineServicer(None, workspace_id=WS, knowledge_base_id=KB, imports=queue)
    context = Context()
    with pytest.raises(grpc.RpcError):
        servicer.GetImport(PB.GetImportRequest(request_id="r", workspace_id="other"), context)
    assert context.status.code == grpc.StatusCode.NOT_FOUND
    plain = EngineServicer(None, workspace_id=WS, knowledge_base_id=KB)
    context = Context()
    with pytest.raises(grpc.RpcError):
        plain.SubmitImport(submit(), context)
    assert context.status.code == grpc.StatusCode.UNIMPLEMENTED


def test_library_job_items_keep_the_file_order(engine):
    queue, _, _ = engine
    job = queue.submit(
        submit(documents=[document(1, filename="a.txt"), document(2, filename="b.txt")])
    )
    settled(queue, job["job_id"], PB.IMPORT_STATE_SUCCEEDED)
    record = queue.load(job["job_id"])
    with Catalog(queue.settings.data_dir) as catalog:
        items = ImportJobs(catalog).items(record["library_job"])
    assert [item["relative_path"].rsplit("/", 1)[1] for item in items] == ["a.txt", "b.txt"]


def test_business_calls_wait_for_queue_ownership_even_with_an_existing_receipt(engine):
    queue, _, _ = engine
    file = document()
    request = PB.DeleteDocumentVersionRequest(
        workspace_id=WS,
        knowledge_base_id=KB,
        request_id="delete-first",
        document_id=file.document_id,
        version=file.version,
        content_sha256=file.content_sha256,
    )
    queue.delete_version(request)
    cold = ImportQueue(queue.settings, queue.library)
    for unready in (cold, queue):
        if unready is queue:
            queue.close()
        servicer = EngineServicer(None, workspace_id=WS, knowledge_base_id=KB, imports=unready)
        for method, payload in [
            (servicer.DeleteDocumentVersion, request),
            (servicer.SubmitImport, submit("late", [file])),
        ]:
            context = Context()
            with pytest.raises(grpc.RpcError):
                method(payload, context)
            assert context.status.code == grpc.StatusCode.UNAVAILABLE


def test_import_results_reach_a_caller_only_under_registered_codes():
    """#76: the library's finer codes are named on purpose; anything else is IMPORT_FAILED."""
    from kb_agent.grpc_service.errors import IMPORT_DETAILS, IMPORT_RESULTS, import_code

    assert import_code("IMPORT_CANCELLED") == "IMPORT_CANCELLED"
    assert import_code("IMPORT_ENCRYPTED") == "IMPORT_PARSE_INVALID"
    assert import_code("IMPORT_FILE_SIZE_LIMIT") == "IMPORT_FILE_TOO_LARGE"
    assert import_code("IMPORT_OCR_UNAVAILABLE") == "IMPORT_PARSER_UNAVAILABLE"
    assert import_code("IMPORT_MEMORY_LIMIT") == "IMPORT_FAILED"
    assert import_code("DOCUMENT_DELETED") == "IMPORT_FAILED"
    assert set(IMPORT_DETAILS.values()) <= IMPORT_RESULTS
