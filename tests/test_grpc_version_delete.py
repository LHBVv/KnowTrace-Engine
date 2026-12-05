"""Version-scoped removal through the authenticated loopback RPC, with self-authored files."""

import threading
import time
from contextlib import contextmanager

import grpc
import pytest
from test_grpc_imports import KB, WS, document, submit
from test_grpc_service import TOKEN, auth, failure, retrieve_request
from test_import_pipeline import ImportEmbedding
from test_persistent_index import FakeFactory

from kb_agent.config import LocalSettings
from kb_agent.grpc_service.imports import ImportQueue
from kb_agent.grpc_service.server import EngineServer
from kb_agent.management import maintenance
from kb_agent.management.library import LibraryService
from kb_agent.retrieval import embedding, persistent
from kb_agent.retrieval.library import LibraryRetriever
from kb_agent.retrieval.runtime import RetrievalRuntime
from knowtrace.engine.v1 import engine_pb2 as pb
from knowtrace.engine.v1 import engine_pb2_grpc


@pytest.fixture
def start_engine(tmp_path, monkeypatch):
    """Reuse the catalog and index between launches. Only vectors and their client are fakes."""
    settings = LocalSettings(
        data_dir=tmp_path / "home",
        grpc_workspace_id=WS,
        grpc_knowledge_base_id=KB,
        dense_search="approximate",
        rerank_enabled=False,
    )
    encoder, clients = ImportEmbedding(), FakeFactory()
    original_store = persistent.IndexStore
    monkeypatch.setenv("KNOWTRACE_ENGINE_TOKEN", TOKEN)
    monkeypatch.setattr(embedding, "create_embedding", lambda _: encoder)
    monkeypatch.setattr(maintenance, "create_embedding", lambda _: encoder)
    monkeypatch.setattr(
        persistent,
        "IndexStore",
        lambda data_dir, **opts: original_store(data_dir, client_factory=clients, **opts),
    )

    @contextmanager
    def launch():
        worker = RetrievalRuntime(
            settings,
            corpus="library",
            factory=lambda s: LibraryRetriever(s, embedder=encoder),
        )
        library = LibraryService(settings)
        library.bind(threading.Lock(), worker)
        queue = ImportQueue(settings, library, poll_seconds=0.01)
        library.initialize()
        queue.start()
        worker.start()
        server = EngineServer(settings, worker, imports=queue, port=0)
        with grpc.insecure_channel(f"127.0.0.1:{server.start()}") as channel:
            try:
                yield engine_pb2_grpc.EngineServiceStub(channel), library
            finally:
                server.stop(0)
                queue.close()
                library.close(close_retrieval=False)
                worker.close()

    return launch


def deletion(file, request_id="delete-1", **overrides):
    fields = dict(
        request_id=request_id,
        workspace_id=WS,
        knowledge_base_id=KB,
        document_id=file.document_id,
        version=file.version,
        content_sha256=file.content_sha256,
    )
    return pb.DeleteDocumentVersionRequest(**(fields | overrides))


def when_idle(method, request):
    # GetImport can report success just before its worker releases the library.
    deadline = time.monotonic() + 10
    while True:
        try:
            return method(request, metadata=auth(), timeout=10)
        except grpc.RpcError as exc:
            if exc.details() != "ENGINE_BUSY" or time.monotonic() >= deadline:
                raise
            time.sleep(0.01)


def absent(stub, request):
    result = when_idle(stub.DeleteDocumentVersion, request)
    assert result.state == pb.DOCUMENT_VERSION_STATE_ABSENT
    for field, value in request.ListFields():
        assert getattr(result, field.name) == value
    return result


def rejected(method, request, status, wire_code):
    code, detail = failure(lambda: method(request, metadata=auth(), timeout=10))
    assert (code, detail.code, detail.request_id) == (status, wire_code, request.request_id)


def wait_job(stub, job_id, expected=pb.IMPORT_STATE_SUCCEEDED):
    request = pb.GetImportRequest(request_id="status", workspace_id=WS, job_id=job_id)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        job = stub.GetImport(request, metadata=auth(), timeout=3).job
        if job.state == expected:
            return job
        assert job.state in (
            pb.IMPORT_STATE_QUEUED,
            pb.IMPORT_STATE_RUNNING,
            pb.IMPORT_STATE_INDEXING,
        ), job
        time.sleep(0.01)
    pytest.fail(f"Job did not settle in time: {job}")


def ingest(stub, *files, request_id):
    job_id = stub.SubmitImport(submit(request_id, files), metadata=auth(), timeout=5).job.job_id
    return wait_job(stub, job_id)


def retrieved(stub):
    response = when_idle(stub.Retrieve, retrieve_request(query="库存", top_k=20))
    return {(chunk.source.document_id, chunk.text) for chunk in response.chunks}


def test_absent_receipt_replays_after_restart_and_blocks_late_submission(start_engine):
    target = document(content=b"Fixture being removed before delivery")
    target.version = "001-revision"
    request = deletion(target)
    with start_engine() as (stub, _):
        for field in ("workspace_id", "knowledge_base_id"):
            rejected(
                stub.DeleteDocumentVersion,
                deletion(target, **{field: "other"}),
                grpc.StatusCode.NOT_FOUND,
                "NOT_FOUND",
            )
        rejected(
            stub.DeleteDocumentVersion,
            deletion(target, content_sha256="abc"),
            grpc.StatusCode.INVALID_ARGUMENT,
            "INVALID_ARGUMENT",
        )
        first = absent(stub, request)
    with start_engine() as (stub, _):
        assert absent(stub, request) == first
        absent(stub, deletion(target, "new-delete"))
        rejected(
            stub.DeleteDocumentVersion,
            deletion(target, version="1"),
            grpc.StatusCode.ALREADY_EXISTS,
            "REQUEST_ID_CONFLICT",
        )
        rejected(
            stub.DeleteDocumentVersion,
            deletion(target, "bad-sha", content_sha256="0" * 64),
            grpc.StatusCode.ALREADY_EXISTS,
            "DOCUMENT_VERSION_CONFLICT",
        )
        rejected(
            stub.SubmitImport,
            submit("late", [target]),
            grpc.StatusCode.FAILED_PRECONDITION,
            "DOCUMENT_VERSION_DELETED",
        )
        rejected(
            stub.SubmitImport,
            submit("delete-1", [document(2)]),
            grpc.StatusCode.ALREADY_EXISTS,
            "REQUEST_ID_CONFLICT",
        )


def test_only_last_owner_removes_shared_revision_and_surviving_file_is_queryable(start_engine):
    first = document(content="库存 AX-17 需记批号。".encode())
    alias = document(content=first.content)
    alias.version = "another-label"
    other = document(2, content="库存 BX-82 用蓝标。".encode())
    with start_engine() as (stub, _):
        ingest(stub, first, other, request_id="both")
        ingest(stub, alias, request_id="alias")
        expected = {
            (first.document_id, first.content.decode()),
            (other.document_id, other.content.decode()),
        }
        assert retrieved(stub) == expected
        rejected(
            stub.DeleteDocumentVersion,
            deletion(first, "both"),
            grpc.StatusCode.ALREADY_EXISTS,
            "REQUEST_ID_CONFLICT",
        )
        rejected(
            stub.DeleteDocumentVersion,
            deletion(first, content_sha256="0" * 64),
            grpc.StatusCode.ALREADY_EXISTS,
            "DOCUMENT_VERSION_CONFLICT",
        )
        assert retrieved(stub) == expected
        absent(stub, deletion(first))
        assert retrieved(stub) == expected
        absent(stub, deletion(alias, "remove-alias"))
        assert retrieved(stub) == {(other.document_id, other.content.decode())}
        # Same external file and filename may receive a fresh version after retirement.
        later = document(content="库存 CY-55 用绿标。".encode())
        later.version = "third"
        ingest(stub, later, request_id="third")
        assert retrieved(stub) == {
            (later.document_id, later.content.decode()),
            (other.document_id, other.content.decode()),
        }


def test_deleting_superseded_version_keeps_current_revision(start_engine):
    old = document(content=b"Archived rule AA-1")
    new = document(content=b"Current rule BB-2")
    new.version = "v2"
    with start_engine() as (stub, _):
        ingest(stub, old, request_id="import-1")
        ingest(stub, new, request_id="import-2")
        assert retrieved(stub) == {(new.document_id, new.content.decode())}
        absent(stub, deletion(old))
        assert retrieved(stub) == {(new.document_id, new.content.decode())}


def test_identical_bytes_under_two_document_ids_keep_the_surviving_owner(start_engine):
    first = document(content=b"Shared edition of the inventory policy")
    other = document(2, content=first.content)
    with start_engine() as (stub, _):
        ingest(stub, first, other, request_id="two-owners")
        absent(stub, deletion(first))
        assert retrieved(stub) == {(other.document_id, other.content.decode())}


def test_retry_after_cleanup_before_absence_receipt_survives_restart(start_engine, monkeypatch):
    target = document(content=b"Fixture target for interrupted confirmation")
    survivor = document(2, content=b"Independent fixture")
    request = deletion(target)
    with start_engine() as (stub, library):
        ingest(stub, target, survivor, request_id="import-both")
        remove = library.remove_import_revisions

        def fail_after_cleanup(targets, retained):
            remove(targets, retained)
            raise OSError("simulated interruption before confirmation")

        monkeypatch.setattr(library, "remove_import_revisions", fail_after_cleanup)
        code, detail = failure(lambda: when_idle(stub.DeleteDocumentVersion, request))
        assert (code, detail.code) == (grpc.StatusCode.UNAVAILABLE, "ENGINE_UNAVAILABLE")
        rejected(
            stub.SubmitImport,
            submit("late", [target]),
            grpc.StatusCode.FAILED_PRECONDITION,
            "DOCUMENT_VERSION_DELETED",
        )
    with start_engine() as (stub, _):
        absent(stub, request)
        assert retrieved(stub) == {(survivor.document_id, survivor.content.decode())}


def test_running_import_retries_same_delete_and_tombstone_blocks_resume(start_engine, monkeypatch):
    file = document()
    deletion_request = deletion(file)
    with start_engine() as (stub, library):
        running = threading.Event()
        release = threading.Event()
        original = library._run_operation

        def gated(*args, check):
            running.set()
            while not release.wait(0.01):
                check()
            return original(*args, check=check)

        monkeypatch.setattr(library, "_run_operation", gated)
        request = submit("started", [file])
        job_id = stub.SubmitImport(request, metadata=auth(), timeout=5).job.job_id
        try:
            assert running.wait(5)
            rejected(
                stub.DeleteDocumentVersion,
                deletion_request,
                grpc.StatusCode.RESOURCE_EXHAUSTED,
                "ENGINE_BUSY",
            )
            stub.StopImport(
                pb.StopImportRequest(request_id="stop", workspace_id=WS, job_id=job_id),
                metadata=auth(),
                timeout=5,
            )
            stopped = wait_job(stub, job_id, pb.IMPORT_STATE_RETRYABLE_FAILED)
        finally:
            release.set()
        assert stopped.can_resume
        absent(stub, deletion_request)
        resume = pb.ResumeImportRequest(request_id="late-resume", workspace_id=WS, job_id=job_id)
        rejected(
            stub.ResumeImport,
            resume,
            grpc.StatusCode.FAILED_PRECONDITION,
            "DOCUMENT_VERSION_DELETED",
        )
        replay = stub.SubmitImport(request, metadata=auth(), timeout=5).job
        assert (replay.job_id, replay.attempt, replay.state) == (
            job_id,
            stopped.attempt,
            stopped.state,
        )
        assert not replay.can_resume
