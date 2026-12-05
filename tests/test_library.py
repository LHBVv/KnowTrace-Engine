"""Ordinary import integration with self-authored files and synthetic encoders."""

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import TypeAdapter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_import_pipeline import ImportEmbedding
from test_persistent_index import FakeFactory
from test_qa_api import FakeGateway, FakeWorker

from kb_agent.api.app import create_app
from kb_agent.config import LocalSettings
from kb_agent.domain.evidence import Evidence
from kb_agent.ingestion.folder_scan import scan_folder
from kb_agent.ingestion.import_pipeline import ImportRunner, pipeline_spec
from kb_agent.management.library import LibraryError, LibraryService
from kb_agent.retrieval.persistent import IndexStore
from kb_agent.retrieval.runtime import RetrievalFailure, RetrievalRuntime
from kb_agent.retrieval.service import RetrievalResult
from kb_agent.storage.catalog import Catalog
from kb_agent.storage.database import StorageError
from kb_agent.storage.import_jobs import ImportJobs, import_lock


class SyntheticRetriever(FakeWorker):
    """Use the existing synthetic evidence through the ordinary result contract."""

    def retrieve(self, question, top_k, *, strategy):
        value = super().retrieve(question)
        evidence = TypeAdapter(tuple[Evidence, ...]).validate_json(
            json.dumps(value["evidence"]), strict=True
        )
        return RetrievalResult(
            value["snapshot_id"], (question,), evidence, json.dumps(value["catalog"]), "{}"
        )


def until(check, *, timeout=60):
    # Hosted Windows CI runs about three times slower than a local run (#33);
    # a passing check returns at once, so the margin only delays failures.
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if value := check():
            return value
        time.sleep(0.05)
    pytest.fail("Synthetic operation did not finish")


@pytest.fixture
def context(tmp_path):
    settings = LocalSettings(data_dir=tmp_path / "home")
    source = tmp_path / "self-authored"
    source.mkdir()
    paths = [source / "synthetic.txt", source / "second.md"]
    for path in paths:
        path.write_text("Synthetic inventory AX-17", encoding="utf-8")
    state = {"calls": [], "fail": False, "wait": None, "after_run_wait": None}
    factory = FakeFactory()

    def operation(operation, job_id, *, check):
        assert operation == "import"
        state["calls"].append(operation)
        if state["wait"] is not None:
            assert state["wait"].wait(10)
        if state["fail"]:
            raise LibraryError("IMPORT_MODEL_MISMATCH")
        with Catalog(settings.data_dir) as catalog:
            result = ImportRunner(
                catalog,
                settings,
                ImportEmbedding(),
                indexes=IndexStore(settings.data_dir, client_factory=factory),
                check=check,
            ).run(job_id)
        if state["after_run_wait"] is not None:
            state["completed"] = True
            assert state["after_run_wait"].wait(10)
        return result

    library = LibraryService(settings, operation_runner=operation)
    library.initialize()
    yield settings, library, state, paths
    if state["wait"] is not None:
        state["wait"].set()
    if state["after_run_wait"] is not None:
        state["after_run_wait"].set()
    library.close()


def create_job(library, names=("synthetic.txt",), *, root=None):
    root = root or library.settings.data_dir.parent / "self-authored"
    with import_lock(library.settings.data_dir), Catalog(library.settings.data_dir) as catalog:
        return ImportJobs(catalog).create(
            root, list(names), pipeline_spec(ImportEmbedding(), library.settings)
        )


def start(library, names=("synthetic.txt",)):
    return library.retry(create_job(library, names))["job_id"]


def finished(library):
    def check():
        view = library.state()
        return view if not view["active"] else None

    return until(check, timeout=60)


def test_retry_runs_real_parser_and_keeps_first_batch_for_second_batch(context):
    settings, library, state, paths = context
    first = start(library)
    assert finished(library)["jobs"][0]["state"] == "succeeded"
    second = start(library, [paths[1].name])
    view = finished(library)
    assert view["total"] == 2 and all(job["state"] == "succeeded" for job in view["jobs"])
    with Catalog(settings.data_dir) as catalog:
        assert len(catalog.snapshot().records()) == 2
        assert all(item["name"] for item in library.detail(first)["items"])
        assert all("name" not in item for item in ImportJobs(catalog).status(second)["items"])


def test_folder_job_freezes_exact_subset_and_reuses_individual_identity(context):
    settings, library, _, paths = context
    start(library)
    original = finished(library)["documents"][0]
    nested = paths[0].parent / "nested"
    nested.mkdir()
    (nested / paths[0].name).write_text("Synthetic second document", encoding="utf-8")
    with Catalog(settings.data_dir) as catalog:
        preview = scan_folder(
            paths[0].parent,
            settings=settings,
            catalog=catalog,
            recursive=True,
            exclude_patterns=["*.md"],
        )
    names = [f["name"] for f in preview["files"]]
    assert names == ["nested/synthetic.txt", "synthetic.txt"]
    job = create_job(library, names)
    (paths[0].parent / "late.txt").write_text("Synthetic late file", encoding="utf-8")
    library.retry(job)
    view = finished(library)
    assert view["total"] == 2 and view["jobs"][0]["state"] == "succeeded"
    assert (
        next(d for d in view["documents"] if d["doc_id"] == original["doc_id"])["revision"]
        == original["revision"]
    )
    assert [item["name"] for item in library.detail(job)["items"]] == names
    child_job = create_job(library, [paths[0].name], root=nested)
    library.retry(child_job)
    assert finished(library)["total"] == 2


def test_cancelling_zip_parser_removes_actual_extracted_plaintext(context, monkeypatch):
    import importlib
    from zipfile import ZipFile

    parsing = importlib.import_module("kb_agent.ingestion.parse_source")
    settings, library, _, paths = context
    archive = paths[0].parent / "cancel.zip"
    with ZipFile(archive, "w") as source:
        source.writestr("nested/a.txt", "Self-authored cancellation sentinel")
    from kb_agent.ingestion.zip_source import preview_zip

    preview = preview_zip(archive, settings=settings, exclude_patterns=[])
    with import_lock(settings.data_dir), Catalog(settings.data_dir) as catalog:
        job = ImportJobs(catalog).create_archive(
            archive,
            ["nested/a.txt"],
            pipeline_spec(ImportEmbedding(), settings),
            preview["version"],
        )
    entered, release, copies = threading.Event(), threading.Event(), []
    original = parsing.load_file

    def blocked(path, **kwargs):
        copies.append(path.parent)
        assert (path.parent / "member/a.txt").read_text() == "Self-authored cancellation sentinel"
        entered.set()
        assert release.wait(10)
        return original(path, **kwargs)

    monkeypatch.setattr(parsing, "load_file", blocked)
    try:
        library.retry(job)
        assert entered.wait(5)
        library.cancel(job)
        assert library.busy and library._activity.locked()
        assert (copies[0] / "member/a.txt").is_file()
        with pytest.raises(StorageError, match="IMPORT_BUSY"), import_lock(settings.data_dir):
            pass
        release.set()
        assert finished(library)["jobs"][0]["error_code"] == "IMPORT_CANCELLED"
        assert not copies[0].exists()
        with Catalog(settings.data_dir) as catalog:
            assert not catalog.snapshot().records()
    finally:
        release.set()


def test_parser_cleanup_failure_blocks_new_operation_and_retrieval_restart(context):
    _, library, _, _ = context

    class Retrieval:
        def pause(self):
            pass

        def start(self):
            pytest.fail("Cannot reopen retrieval after owned plaintext cleanup failed")

        def close(self):
            pass

    library.bind(threading.Lock(), Retrieval())
    library._run_operation = lambda *args, **kwargs: {"error_code": "LIBRARY_CLEANUP_FAILED"}
    start(library)
    view = finished(library)
    assert not view["available"] and view["error_code"] == "LIBRARY_CLEANUP_FAILED"
    with pytest.raises(LibraryError, match="LIBRARY_CLEANUP_FAILED"):
        library.retry("a" * 32)


def test_concurrent_retry_starts_existing_job_once(context):
    settings, library, state, _ = context
    state["wait"] = threading.Event()
    job = create_job(library)

    def retry():
        try:
            return library.retry(job)
        except LibraryError as exc:
            return exc.code

    with ThreadPoolExecutor(2) as pool:
        replies = list(pool.map(lambda _: retry(), range(2)))
    assert replies.count({"job_id": job}) == 1
    assert replies.count("IMPORT_BUSY") == 1
    until(lambda: state["calls"].count("import") == 1)
    with Catalog(settings.data_dir) as catalog:
        assert catalog._connection.execute("SELECT count(*) FROM import_jobs").fetchone()[0] == 1
    state["wait"].set()
    finished(library)


def test_preclaim_failure_is_visible_and_retry_survives_new_service(context):
    settings, library, state, _ = context
    state["fail"] = True
    job = start(library)
    view = finished(library)["jobs"][0]
    assert view["state"] == "retryable_failed" and view["run_error"] == "IMPORT_MODEL_MISMATCH"
    state["fail"] = False
    library.close()  # Restart releases the staging owner lease before the new service.
    other = LibraryService(settings, operation_runner=library._run_operation)
    other.initialize()
    try:
        assert other.state()["jobs"][0]["can_retry"]
        assert other.state()["jobs"][0]["error_code"] == "IMPORT_MODEL_MISMATCH"
        other.retry(job)
        assert finished(other)["jobs"][0]["state"] == "succeeded"
        with pytest.raises(LibraryError, match="IMPORT_TERMINAL"):
            other.retry(job)
    finally:
        other.close()


def test_cross_process_lock_prevents_retry_without_consuming_existing_job(context):
    settings, library, _, _ = context
    job = create_job(library)
    with import_lock(settings.data_dir), pytest.raises(StorageError, match="IMPORT_BUSY"):
        library.retry(job)
    assert library.detail(job)["state"] == "queued"
    assert not library._activity.locked()


def test_cancel_during_preparation_never_starts_import_and_allows_next_job(context):
    _, library, state, _ = context
    entered, release = threading.Event(), threading.Event()

    class Retrieval:
        def pause(self):
            entered.set()
            assert release.wait(5)

        def start(self):
            pass

        def close(self):
            release.set()

    library.bind(threading.Lock(), Retrieval())
    job = start(library)
    assert entered.wait(5)
    library.cancel(job)
    library.cancel(job)
    assert library.state()["active"]["stage"] == "cancelling"
    with pytest.raises(LibraryError, match="IMPORT_BUSY"):
        library.retry("a" * 32)
    release.set()
    view = finished(library)["jobs"][0]
    assert view["error_code"] == "IMPORT_CANCELLED"
    assert not view["can_cancel"] and view["can_retry"]
    assert "import" not in state["calls"]
    assert not library._activity.locked()
    start(library, ["second.md"])
    assert finished(library)["jobs"][1]["state"] == "succeeded"


def test_cancel_and_completion_race_preserves_success_and_other_task(context):
    _, library, state, _ = context
    state["after_run_wait"] = threading.Event()
    job = start(library)
    until(lambda: state.get("completed"))
    with pytest.raises(LibraryError, match="IMPORT_BUSY"):
        library.cancel("a" * 32 if job != "a" * 32 else "b" * 32)
    library.cancel(job)
    state["after_run_wait"].set()  # The durable success preceded the cancellation.
    assert finished(library)["jobs"][0]["state"] == "succeeded"
    library.cancel(job)
    assert library.detail(job)["state"] == "succeeded"


def test_cancel_idle_failure_persists_and_successful_content_is_retained(context):
    settings, library, state, _ = context
    job = start(library)
    finished(library)
    state["fail"] = True
    failed = start(library, ["second.md"])
    finished(library)
    library.cancel(failed)
    assert library.detail(failed)["error_code"] == "IMPORT_CANCELLED"
    assert next(j for j in library.state()["jobs"] if j["job_id"] == failed)["run_error"] is None
    with Catalog(settings.data_dir) as catalog:
        assert len(catalog.snapshot().records()) == 1
        assert ImportJobs(catalog).status(job)["state"] == "succeeded"


@pytest.mark.parametrize("phase", ["parsing", "chunking", "indexing"])
def test_cancel_waits_for_ordinary_call_and_prevents_late_publication(context, monkeypatch, phase):
    import importlib

    parsing = importlib.import_module("kb_agent.ingestion.parse_source")
    settings, library, _, _ = context
    entered, release = threading.Event(), threading.Event()
    target, name = {
        "parsing": (parsing, "load_file"),
        "chunking": (ImportEmbedding, "chunk_records"),
        "indexing": (ImportEmbedding, "encode_documents"),
    }[phase]
    original = getattr(target, name)

    def blocked(*args, **kwargs):
        result = original(*args, **kwargs)
        entered.set()
        assert release.wait(10)
        return result

    monkeypatch.setattr(target, name, blocked)
    job = start(library)
    try:
        assert entered.wait(5)
        library.cancel(job)
        assert library.busy and library._activity.locked()
        with pytest.raises(LibraryError, match="IMPORT_BUSY"):
            library.retry(job)
        with pytest.raises(StorageError, match="IMPORT_BUSY"), import_lock(settings.data_dir):
            pass
        release.set()
        view = finished(library)
        assert view["jobs"][0]["error_code"] == "IMPORT_CANCELLED"
        assert library.detail(job)["counts"]["running"] == 0
        assert not list((settings.data_dir / "storage/indexes/refs").glob("*.json"))
        with Catalog(settings.data_dir) as catalog:
            assert len(catalog.snapshot().records()) == (1 if phase == "indexing" else 0)
        library.retry(job)
        assert finished(library)["jobs"][0]["state"] == "succeeded"
        assert not library._activity.locked()
    finally:
        release.set()


def test_failed_retriever_close_keeps_service_owner_lease_until_retry(context):
    _, library, _, _ = context

    class Retrieval:
        fails = True

        def close(self):
            if self.fails:
                raise RuntimeError("synthetic close failure")

    resource = Retrieval()
    library._retrieval = resource
    with pytest.raises(LibraryError, match="LIBRARY_CLEANUP_FAILED"):
        library.close()
    assert library._lease is not None
    with (
        pytest.raises(StorageError, match="IMPORT_BUSY"),
        import_lock(library.settings.data_dir, owner=True),
    ):
        pass
    resource.fails = False
    library.close()
    assert library._lease is None


def test_maintenance_cancel_holds_activity_until_ordinary_call_returns(context, monkeypatch):
    from kb_agent.management import maintenance

    settings, library, _, _ = context
    entered, release = threading.Event(), threading.Event()

    def blocked(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return {"documents": 0}

    monkeypatch.setattr(maintenance, "execute", blocked)
    library._run_operation = library._execute_operation
    job = library.maintenance("duplicates", {})["job_id"]
    try:
        assert entered.wait(5)
        library.cancel_maintenance(job)
        assert library.busy and library._activity.locked()
        with pytest.raises(StorageError, match="IMPORT_BUSY"), import_lock(settings.data_dir):
            pass
        with pytest.raises(LibraryError, match="IMPORT_BUSY"):
            library.maintenance("duplicates", {})
        release.set()
        until(lambda: not library.busy)
        result = library.maintenance_state()["jobs"][0]
        assert result["state"] == "failed" and result["error_code"] == "MAINTENANCE_CANCELLED"
        assert not library._activity.locked()
    finally:
        release.set()


def test_failed_retriever_close_retains_ownership_and_blocks_reload():
    class Retriever:
        fails = True

        def close(self):
            if self.fails:
                raise RuntimeError("synthetic close failure")

    child = Retriever()
    worker = RetrievalRuntime(None, factory=lambda settings: child)
    worker.start()
    with pytest.raises(RuntimeError):
        worker.pause()
    assert not worker.ready
    with pytest.raises(RetrievalFailure):
        worker.start()
    child.fails = False
    worker.close()
    assert worker._backend is None
    with pytest.raises(RetrievalFailure):
        worker.start()


def test_api_import_gates_qa_but_lists_remain_available(context):
    settings, library, state, _ = context
    settings = LocalSettings(**(settings.model_dump() | {"retrieval_profile": "legacy-small"}))
    state["wait"] = threading.Event()
    worker = RetrievalRuntime(settings, factory=lambda _: SyntheticRetriever())
    gateway = FakeGateway()
    with TestClient(
        create_app(settings, worker=worker, gateway=gateway, library=library),
        base_url="http://127.0.0.1:8765",
    ) as client:
        until(lambda: client.get("/ready").status_code == 200)
        job = create_job(library)
        created = client.post(f"/library/imports/{job}/retry", json={})
        assert created.status_code == 200
        until(lambda: not worker.ready)
        assert client.get("/ready").json()["importing"] is True
        assert client.get("/library/state").status_code == 200
        assert client.post("/qa", json={"question": "Synthetic?"}).status_code == 429
        state["wait"].set()
        finished(library)
        assert client.get("/ready").status_code == 200
        assert client.get("/ready").json()["importing"] is False
        assert client.get("/health").json()["corpus"] == "builtin-synthetic-v1"
        assert client.post("/qa", json={"question": "Synthetic?"}).status_code == 200


def test_initial_start_reserves_import_gate_before_worker_exists(context):
    settings, library, state, _ = context
    entered, release = threading.Event(), threading.Event()

    class DelayedWorker(RetrievalRuntime):
        first = True

        def start(self):
            if self.first:
                self.first = False
                entered.set()
                assert release.wait(10)
            super().start()

        def close(self):
            release.set()
            super().close()

    worker = DelayedWorker(settings, factory=lambda _: SyntheticRetriever())
    with TestClient(
        create_app(settings, worker=worker, gateway=FakeGateway(), library=library),
        base_url="http://127.0.0.1:8765",
    ) as client:
        assert entered.wait(5)
        job = create_job(library)
        route = f"/library/imports/{job}/retry"
        try:
            assert worker._backend is None
            assert client.post(route, json={}).status_code == 409
            assert library.detail(job)["state"] == "queued" and "import" not in state["calls"]
        finally:
            release.set()
        until(lambda: client.get("/ready").status_code == 200)
        assert client.post(route, json={}).status_code == 200
        assert finished(library)["error_code"] is None


def test_successful_restore_clears_previous_restart_error(context):
    settings, library, _, _ = context

    class RecoveryWorker(RetrievalRuntime):
        fails = True

        def start(self):
            if self.fails:
                raise RetrievalFailure("RETRIEVAL_NOT_READY")
            super().start()

    worker = RecoveryWorker(settings, factory=lambda _: SyntheticRetriever())
    library.bind(threading.Lock(), worker)
    start(library)
    assert finished(library)["error_code"] == "LIBRARY_RETRIEVAL_RESTART_FAILED"
    worker.fails = False
    start(library, ["second.md"])
    assert finished(library)["error_code"] is None
    assert worker.ready


def test_api_has_no_native_selection_or_import_creation_routes(context):
    settings, library, _, _ = context
    worker = RetrievalRuntime(settings, factory=lambda _: SyntheticRetriever())
    with TestClient(
        create_app(settings, worker=worker, gateway=FakeGateway(), library=library),
        base_url="http://127.0.0.1:8765",
    ) as client:
        for route in (
            "/library/select",
            "/library/select-folder",
            "/library/select-archive",
            "/library/selections/" + "a" * 32 + "/preview-archive",
            "/library/selections/" + "a" * 32 + "/cancel",
            "/library/imports",
        ):
            assert client.post(route, json={}).status_code == 404
        # Common request boundaries remain enforced for existing task mutations.
        route = "/library/imports/" + "a" * 32 + "/retry"
        assert (
            client.post(route, json={}, headers={"Origin": "https://example.invalid"}).status_code
            == 403
        )
        assert (
            client.post(route, content="{}", headers={"Content-Type": "text/plain"}).status_code
            == 415
        )
        assert (
            client.post(
                route,
                content=json.dumps({"x": "a" * 9000}),
                headers={"Content-Type": "application/json"},
            ).status_code
            == 413
        )
        page = client.get("/library")
        assert (
            page.status_code == 200
            and "script-src 'self'" in page.headers["content-security-policy"]
        )
        assert client.get("/assets/library.js").status_code == 200
        assert client.get("/library/imports/unknown").status_code == 422
        assert "selection" not in library.state()
        assert not library.state()["jobs"]


def test_manual_browser_api_has_no_native_picker(tmp_path):
    with TestClient(
        create_app(LocalSettings(data_dir=tmp_path), worker=FakeWorker(), gateway=FakeGateway()),
        base_url="http://127.0.0.1:8765",
    ) as client:
        assert client.get("/library/state").json() == {"enabled": False}
        assert client.post("/library/select", json={}).status_code == 404
        assert client.post("/library/select-folder", json={}).status_code == 404


def test_default_operation_reports_preclaim_failure_without_model_loading(tmp_path):
    library = LibraryService(LocalSettings(data_dir=tmp_path))
    library.initialize()
    try:
        with pytest.raises(StorageError, match="IMPORT_REQUEST_INVALID"):
            library._execute_operation("import", "invalid", check=lambda: None)
        assert not (tmp_path / "storage/library-staging").exists()
    finally:
        library.close()


def test_shutdown_retains_owner_and_staging_until_ordinary_parser_returns(context, monkeypatch):
    import importlib

    parsing = importlib.import_module("kb_agent.ingestion.parse_source")
    settings, library, _, _ = context
    entered, release, copies, closed = threading.Event(), threading.Event(), [], []
    original = parsing.load_file

    class Retrieval:
        def pause(self):
            pass

        def start(self):
            pytest.fail("Shutdown cannot restart retrieval")

        def close(self):
            closed.append(True)

    library.bind(threading.Lock(), Retrieval())

    def blocked(path, **kwargs):
        copies.append(path.parent)
        entered.set()
        assert release.wait(10)
        return original(path, **kwargs)

    monkeypatch.setattr(parsing, "load_file", blocked)
    job = start(library)
    try:
        assert entered.wait(5)
        thread = next(iter(library._threads))
        with monkeypatch.context() as instant_join:
            instant_join.setattr(thread, "join", lambda timeout: None)
            with pytest.raises(LibraryError, match="LIBRARY_CLEANUP_FAILED"):
                library.close()
        assert library._lease is not None and library._activity.locked()
        assert copies[0].is_dir() and not closed
        with (
            pytest.raises(StorageError, match="IMPORT_BUSY"),
            import_lock(settings.data_dir, owner=True),
        ):
            pass
        with pytest.raises(StorageError, match="IMPORT_BUSY"), import_lock(settings.data_dir):
            pass
        release.set()
        until(lambda: not library.busy)
        assert not copies[0].exists()
        with Catalog(settings.data_dir) as catalog:
            assert not catalog.snapshot().records()
            assert ImportJobs(catalog).status(job)["error_code"] == "IMPORT_CANCELLED"
        library.close()
        assert closed and library._lease is None
    finally:
        release.set()


def test_retriever_initialization_failure_keeps_failed_cleanup_owned_until_retry():
    class Retriever:
        fails = True

        def initialize(self):
            raise RuntimeError("synthetic start failed")

        def close(self):
            if self.fails:
                raise RuntimeError("synthetic close failed")

    child = Retriever()
    worker = RetrievalRuntime(None, factory=lambda settings: child, corpus="library")
    with pytest.raises(RetrievalFailure):
        worker.start()
    assert worker._backend is child
    with pytest.raises(RetrievalFailure):
        worker.start()
    child.fails = False
    worker.close()
    assert worker._backend is None
