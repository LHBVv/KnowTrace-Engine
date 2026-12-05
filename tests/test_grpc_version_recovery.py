"""Crash, scope upgrade and derived-revision boundaries of version deletion."""

import json
import sqlite3
from contextlib import closing

import grpc
import pytest
from test_grpc_answer import answer_request, events, read_request
from test_grpc_imports import WS, document, submit
from test_grpc_service import auth, failure, retrieve_request
from test_grpc_version_delete import (
    absent,
    deletion,
    ingest,
    rejected,
    retrieved,
    wait_job,
    when_idle,
)
from test_grpc_version_delete import start_engine as start_engine
from test_qa_api import FakeGateway

from kb_agent.grpc_service import imports as queue_module
from kb_agent.grpc_service.answer import run_key
from kb_agent.grpc_service.errors import EngineFailure
from kb_agent.grpc_service.imports import ImportQueue
from kb_agent.grpc_service.server import EngineServer
from kb_agent.management import maintenance
from kb_agent.management.library import LibraryService
from kb_agent.qa.library_access import LibraryAccess
from kb_agent.qa.pipeline import QAPipeline
from kb_agent.retrieval import embedding
from kb_agent.storage.catalog import Catalog
from kb_agent.storage.import_jobs import import_lock
from kb_agent.storage.qa_runs import RunStore
from knowtrace.engine.v1 import engine_pb2 as pb


def assert_mapping_unavailable(stub):
    request = retrieve_request(request_id="read-without-mapping")
    code, detail = failure(lambda: when_idle(stub.Retrieve, request))
    assert (code, detail.code, detail.request_id) == (
        grpc.StatusCode.UNAVAILABLE,
        "ENGINE_UNAVAILABLE",
        request.request_id,
    )


def test_failed_mapping_write_resumes_same_completed_library_job(start_engine, monkeypatch):
    file = document(content=b"Self-authored inventory label AX-675")
    write = queue_module._write
    failed_paths = []

    def fail_first_mapping(path, value):
        if path.parent.name == "documents" and not failed_paths:
            failed_paths.append(path)
            raise OSError(f"Simulated mapping failure at {path}")
        return write(path, value)

    monkeypatch.setattr(queue_module, "_write", fail_first_mapping)
    with start_engine() as (stub, library):
        job_id = stub.SubmitImport(submit("import", [file]), metadata=auth(), timeout=5).job.job_id
        failed = wait_job(stub, job_id, pb.IMPORT_STATE_RETRYABLE_FAILED)
        assert failed.can_resume and failed.error.code == "IMPORT_FAILED"
        assert failed.attempt == 1 and failed.files[0].state == pb.IMPORT_FILE_STATE_SUCCEEDED
        assert len(failed_paths) == 1 and not failed_paths[0].exists()
        ledger = library.settings.data_dir / "grpc-imports" / "jobs" / f"{job_id}.json"
        library_job = json.loads(ledger.read_bytes())["library_job"]
        assert library_job
        assert_mapping_unavailable(stub)
        resume = pb.ResumeImportRequest(request_id="repair-mapping", workspace_id=WS, job_id=job_id)
        assert stub.ResumeImport(resume, metadata=auth(), timeout=5).job.job_id == job_id
        assert wait_job(stub, job_id).attempt == 1
        assert json.loads(ledger.read_bytes())["library_job"] == library_job
        assert retrieved(stub) == {(file.document_id, file.content.decode())}
    with start_engine() as (stub, _):
        assert wait_job(stub, job_id).attempt == 1
        assert retrieved(stub) == {(file.document_id, file.content.decode())}


@pytest.mark.parametrize("malformed_mapping", [None, {"document_id": "", "version": "v1"}])
def test_malformed_mapping_cannot_return_an_internal_document_id(start_engine, malformed_mapping):
    file = document(content=b"Self-authored inventory label BM-234")
    with start_engine() as (stub, library):
        ingest(stub, file, request_id="before-corruption")
        assert retrieved(stub) == {(file.document_id, file.content.decode())}
        (mapping,) = (library.settings.data_dir / "grpc-imports" / "documents").glob("*.json")
        queue_module._write(mapping, malformed_mapping)
        assert_mapping_unavailable(stub)


def test_missing_mapping_refuses_generation_and_historical_evidence(start_engine, monkeypatch):
    gateway = FakeGateway()

    def with_qa(settings, worker, *, imports, port):
        fingerprint = embedding.create_embedding(settings).fingerprint
        monkeypatch.setattr("kb_agent.qa.pipeline.model_fingerprint", lambda *_: fingerprint)
        pipeline = QAPipeline(
            worker,
            gateway,
            RunStore(settings.data_dir / "app-runs"),
            settings,
            corpus="library",
            library_access=LibraryAccess(settings),
            activity_lock=imports.library._activity,
        )
        return EngineServer(settings, worker, imports=imports, pipeline=pipeline, port=port)

    monkeypatch.setattr("test_grpc_version_delete.EngineServer", with_qa)
    file = document(content="自编报销规则要求先审核，再交财务。".encode())
    with start_engine() as (stub, library):
        ingest(stub, file, request_id="import-for-qa")
        request = answer_request(question="自编报销规则是什么？")
        done = events(stub, request)[-1].done
        assert done.result.citations[0].source.document_id == file.document_id
        assert len(gateway.calls) == 1
        data_dir = library.settings.data_dir
        (mapping,) = (data_dir / "grpc-imports" / "documents").glob("*.json")
        original_mapping = json.loads(mapping.read_bytes())
        mapping.unlink()
        blocked = answer_request(request_id="blocked-answer", question=request.question)
        stream = stub.Answer(blocked, metadata=auth(), timeout=10)
        code, detail = failure(lambda: next(stream))
        assert (code, detail.code, detail.request_id) == (
            grpc.StatusCode.UNAVAILABLE,
            "ENGINE_UNAVAILABLE",
            blocked.request_id,
        )
        assert len(gateway.calls) == 1
        assert not RunStore(data_dir / "app-runs").exists(run_key(WS, blocked.request_id))

        queue_module._write(mapping, original_mapping)
        absent(stub, deletion(file))
        with Catalog(data_dir) as catalog:
            assert catalog.corpus_descriptor()["documents"] == []
        read = read_request(target=request.request_id)
        historical = stub.GetRun(read, metadata=auth(), timeout=5).run
        assert historical.result.citations[0].source.document_id == file.document_id
        mapping.unlink()
        rejected(stub.GetRun, read, grpc.StatusCode.UNAVAILABLE, "ENGINE_UNAVAILABLE")


def test_restart_before_library_job_creation_can_resume_first_attempt(start_engine, monkeypatch):
    file = document(content=b"Self-authored inventory label CR-418")
    # Set up the durable boundary after Submit and before the worker creates a SQL job.
    with monkeypatch.context() as paused:
        paused.setattr(ImportQueue, "_loop", lambda queue: queue._closing.wait())
        with start_engine() as (stub, library):
            job_id = stub.SubmitImport(
                submit("accepted", [file]), metadata=auth(), timeout=5
            ).job.job_id
            ledger = library.settings.data_dir / "grpc-imports" / "jobs" / f"{job_id}.json"
    record = json.loads(ledger.read_bytes())
    assert record["phase"] == "queued" and record["library_job"] is None
    queue_module._write(ledger, dict(record, phase="running"))
    with start_engine() as (stub, _):
        failed = wait_job(stub, job_id, pb.IMPORT_STATE_RETRYABLE_FAILED)
        assert (
            failed.error.code == "IMPORT_INTERRUPTED" and failed.can_resume and failed.attempt == 0
        )
        resume = pb.ResumeImportRequest(
            request_id="resume-first-attempt", workspace_id=WS, job_id=job_id
        )
        assert stub.ResumeImport(resume, metadata=auth(), timeout=5).job.job_id == job_id
        assert wait_job(stub, job_id).attempt == 1
        assert retrieved(stub) == {(file.document_id, file.content.decode())}


def assert_start_refused(settings):
    library = LibraryService(settings)
    library.initialize()
    queue = ImportQueue(settings, library)
    try:
        with pytest.raises(EngineFailure, match="ENGINE_NOT_READY"):
            queue.start()
    finally:
        queue.close()
        library.close(close_retrieval=False)


@pytest.fixture
def legacy(start_engine, tmp_path):
    file = document(content=b"Self-authored legacy inventory 101")
    with start_engine() as (stub, library):
        ingest(stub, file, request_id="legacy-import")
        settings = library.settings
    root = settings.data_dir / "grpc-imports"
    assert root.is_relative_to(tmp_path)
    # A v0 import had the same JSON and catalog rows, before either fence file existed.
    (root / "deletions.required").unlink()
    (root / "deletions.sqlite3").unlink()
    return settings, file, root


def test_v0_jobs_prove_scope_before_upgrade_and_can_be_removed(legacy, start_engine):
    settings, file, _ = legacy
    assert_start_refused(settings.model_copy(update={"grpc_knowledge_base_id": "another-kb"}))
    with start_engine() as (stub, _):
        assert retrieved(stub) == {(file.document_id, file.content.decode())}
        absent(stub, deletion(file))
        for _ in range(2):
            code, detail = failure(lambda: when_idle(stub.Retrieve, retrieve_request(query="库存")))
            assert (code, detail.code) == (grpc.StatusCode.UNAVAILABLE, "ENGINE_UNAVAILABLE")
        with Catalog(settings.data_dir) as catalog:
            assert catalog.corpus_descriptor()["documents"] == []


@pytest.mark.parametrize("versions_already_written", [False, True])
def test_incomplete_v0_submit_cannot_establish_ownership(legacy, versions_already_written):
    settings, _, root = legacy
    next((root / "keys").glob("*.json")).unlink()
    if not versions_already_written:
        next((root / "versions").glob("*.json")).unlink()
    assert_start_refused(settings)
    assert not (root / "deletions.required").exists()


def test_lost_fence_database_cannot_be_recreated_as_v0(start_engine, tmp_path):
    with start_engine() as (stub, library):
        absent(stub, deletion(document()))
        settings = library.settings
    root = settings.data_dir / "grpc-imports"
    assert root.is_relative_to(tmp_path) and (root / "deletions.required").is_file()
    (root / "deletions.sqlite3").unlink()
    assert_start_refused(settings)
    assert not (root / "deletions.sqlite3").exists()


def test_live_queue_refuses_a_different_ledger_identity(start_engine, tmp_path):
    file = document()
    request = deletion(file)
    with start_engine() as (stub, library):
        absent(stub, request)
        path = library.settings.data_dir / "grpc-imports" / "deletions.sqlite3"
        assert path.is_relative_to(tmp_path)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("UPDATE identity SET id='different-generation'")
        rejected(
            stub.DeleteDocumentVersion, request, grpc.StatusCode.UNAVAILABLE, "ENGINE_UNAVAILABLE"
        )
        rejected(
            stub.SubmitImport,
            submit("new-submit", [file]),
            grpc.StatusCode.UNAVAILABLE,
            "ENGINE_UNAVAILABLE",
        )


@pytest.mark.parametrize("already_applied", [False, True])
def test_restart_retries_pending_receipt_without_rebinding_key(
    start_engine, monkeypatch, already_applied
):
    file = document(content=b"Self-authored recovery inventory 675")
    other = document(2, content=b"Self-authored retained inventory 676")
    request = deletion(file)
    with start_engine() as (stub, library):
        ingest(stub, file, other, request_id="import")
        remove = library.remove_import_revisions

        def fail(resolve):
            if already_applied:
                remove(resolve)
            raise OSError("injected local failure")

        monkeypatch.setattr(library, "remove_import_revisions", fail)
        code, detail = failure(lambda: when_idle(stub.DeleteDocumentVersion, request))
        assert (code, detail.code) == (grpc.StatusCode.UNAVAILABLE, "ENGINE_UNAVAILABLE")
    with start_engine() as (stub, _):
        rejected(
            stub.DeleteDocumentVersion,
            deletion(other),
            grpc.StatusCode.ALREADY_EXISTS,
            "REQUEST_ID_CONFLICT",
        )
        rejected(
            stub.SubmitImport,
            submit("fresh-late", [file]),
            grpc.StatusCode.FAILED_PRECONDITION,
            "DOCUMENT_VERSION_DELETED",
        )
        absent(stub, request)
        assert retrieved(stub) == {(other.document_id, other.content.decode())}


def test_unowned_current_revision_after_migration_cannot_confirm_absence(start_engine):
    file = document(content=b"Self-authored migration inventory 773")
    with start_engine() as (stub, library):
        ingest(stub, file, request_id="migrated-file")
        settings = library.settings
    encoder = embedding.create_embedding(settings)
    encoder.fingerprint["chunking"] = "synthetic-other-chunking"
    encoder.rehash()
    with import_lock(settings.data_dir), Catalog(settings.data_dir) as catalog:
        result = maintenance.rebuild(catalog, settings, migrate=True, embedder=encoder)
        assert result["index_ready"]
        assert catalog.corpus_descriptor()["documents"][0]["current_revision"] == 2
    with start_engine() as (stub, _):
        expected = {(file.document_id, file.content.decode())}
        assert retrieved(stub) == expected
        rejected(
            stub.DeleteDocumentVersion,
            deletion(file),
            grpc.StatusCode.UNAVAILABLE,
            "ENGINE_UNAVAILABLE",
        )
        assert retrieved(stub) == expected
