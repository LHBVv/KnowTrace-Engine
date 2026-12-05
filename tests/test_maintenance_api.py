"""Maintenance API/desktop coordination with synthetic records and fake retrieval."""

import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_m2_maintenance import legacy_feedback, populate
from test_qa_api import FakeGateway, FakeWorker

from kb_agent.api.app import create_app
from kb_agent.config import LocalSettings
from kb_agent.management.library import LibraryService
from kb_agent.management.maintenance import run
from kb_agent.storage.catalog import Catalog
from kb_agent.storage.database import StorageError
from kb_agent.storage.maintenance import create_job, job_state


@pytest.fixture
def app_context(tmp_path, monkeypatch):
    settings = LocalSettings(data_dir=tmp_path / "home", retrieval_profile="legacy-small")
    doc, _ = populate(settings.data_dir, tmp_path)

    def operation_runner(operation, job_id, *, check):
        assert operation == "maintenance"
        run(settings, job_id, check=check)

    library = LibraryService(settings, operation_runner=operation_runner)
    worker = FakeWorker()
    worker.pause = worker.close
    with TestClient(
        create_app(settings, library=library, worker=worker, gateway=FakeGateway()),
        base_url="http://127.0.0.1:8765",
    ) as client:
        deadline = time.monotonic() + 5
        while not client.get("/health").json()["initialized"]:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        yield client, library, settings, doc


@pytest.mark.parametrize(
    "body",
    [
        dict(action="delete", doc_id="a" * 32, confirmed=False),
        dict(action="relocate", doc_id="a" * 32, path="C:/secret.txt", confirmed=True),
        dict(action="rebuild", backup_id="a" * 32, confirmed=True),
    ],
)
def test_maintenance_rejects_unconfirmed_arbitrary_path_or_wrong_fields(app_context, body):
    client, _, _, _ = app_context
    assert client.post("/library/maintenance", json=body).status_code == 422


@pytest.mark.parametrize(
    "action", ["backup", "restore_preview", "restore", "diagnostics", "relocate"]
)
def test_retired_desktop_actions_cannot_be_submitted_or_retried(app_context, action):
    client, _, settings, _ = app_context
    assert (
        client.post("/library/maintenance", json=dict(action=action, confirmed=True)).status_code
        == 422
    )
    with Catalog(settings.data_dir) as catalog:
        job = create_job(catalog, "duplicates", {})
        catalog._connection.execute(
            "UPDATE maintenance_jobs SET action=?,state='failed' WHERE job_id=?", (action, job)
        )
    response = client.post(f"/library/maintenance/{job}/retry", json=dict(confirmed=True))
    assert response.status_code == 422
    assert response.json()["error_code"] == "MAINTENANCE_REQUEST_INVALID"


def test_metadata_and_maintenance_round_trip(app_context):
    client, library, _, doc = app_context
    values = dict(
        report_type="type", project_stage="stage", document_date="2026-10-04", business_version="1"
    )
    assert client.post(f"/library/documents/{doc}/metadata", json=values).status_code == 200
    assert client.get(f"/library/documents/{doc}").json()["metadata"] == dict(
        values, project_name=""
    )
    response = client.post("/library/maintenance", json=dict(action="duplicates", confirmed=True))
    assert response.status_code == 200
    deadline = time.monotonic() + 5
    while library.busy:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    view = client.get("/library/maintenance").json()
    assert view["jobs"][0]["state"] == "succeeded"
    assert view["jobs"][0]["result"]["pairs"] == []


def test_retired_feedback_routes_and_jobs_cannot_be_submitted_or_retried(app_context):
    client, library, settings, _ = app_context
    assert client.get("/support/feedback").status_code == 404
    assert client.post("/runs/" + "a" * 32 + "/feedback", json={"rating": "up"}).status_code == 404
    assert (
        client.post(
            "/library/maintenance", json=dict(action="feedback_export", confirmed=True, items=[])
        ).status_code
        == 422
    )
    with Catalog(settings.data_dir) as catalog:
        job = create_job(catalog, "duplicates", {})
        catalog._connection.execute(
            "UPDATE maintenance_jobs SET action='feedback_export',state='failed' WHERE job_id=?",
            (job,),
        )
    with pytest.raises(StorageError, match="MAINTENANCE_REQUEST_INVALID"):
        library.retry_maintenance(job)


def test_staging_owner_lease_prevents_second_service_cleaning_active_tree(app_context):
    _, _, settings, _ = app_context
    second = LibraryService(settings)
    try:
        second.initialize()
        assert not second.state()["available"]
    finally:
        second.close()


@pytest.mark.parametrize(
    "body",
    [
        dict(action="delete_run", run_id="a" * 32, confirmed=False),
        dict(action="delete_run", doc_id="a" * 32, confirmed=True),
        dict(action="delete_run", run_id="../outside", confirmed=True),
        dict(action="delete_run", run_id="a" * 32, path="C:/private", confirmed=True),
    ],
)
def test_run_delete_requires_exact_id_and_confirmation(app_context, body):
    client, _, _, _ = app_context
    assert client.post("/library/maintenance", json=body).status_code == 422


def test_run_delete_uses_shared_activity_gate_and_then_denies_all_read_surfaces(app_context):
    client, library, settings, _ = app_context
    response = client.post("/qa", json={"question": "自编问题"})
    identifier = response.json()["request_id"]
    with Catalog(settings.data_dir) as catalog:
        legacy_feedback(catalog, identifier, "down", "自编旧反馈")
    body = dict(action="delete_run", run_id=identifier, confirmed=True)
    assert library._activity.acquire(False)
    try:
        denied = client.post("/library/maintenance", json=body)
        assert denied.status_code == 409 and denied.json()["error_code"] == "IMPORT_BUSY"
        assert (settings.data_dir / "app-runs" / (identifier + ".json")).exists()
    finally:
        library._activity.release()
    reply = client.post("/library/maintenance", json=body)
    assert reply.status_code == 200
    deadline = time.monotonic() + 5
    while library.busy:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    jobs = client.get("/library/maintenance").json()["jobs"]
    assert jobs[0]["result"] == dict(deleted=True, run_id=identifier)
    assert jobs[0]["state"] == "succeeded"
    for suffix in ("trace", "process", "citations/E1.S1"):
        value = client.get(f"/runs/{identifier}/{suffix}")
        assert value.status_code == 404 and value.json()["error_code"] == "RUN_DELETED"
    with Catalog(settings.data_dir) as catalog:
        assert catalog._connection.execute("SELECT count(*) FROM feedback").fetchone()[0] == 0


def test_run_delete_rejects_mismatched_injected_store(app_context):
    from kb_agent.storage.qa_runs import RunStore

    client, _, settings, _ = app_context
    client.app.state.pipeline.store = RunStore(settings.data_dir / "different")
    reply = client.post(
        "/library/maintenance", json=dict(action="delete_run", run_id="a" * 32, confirmed=True)
    )
    assert reply.status_code == 422
    assert reply.json()["error_code"] == "MAINTENANCE_REQUEST_INVALID"


def test_delete_retry_rechecks_canonical_store_before_creating_a_job(app_context):
    from kb_agent.storage.qa_runs import RunStore

    client, _, settings, _ = app_context
    with Catalog(settings.data_dir) as catalog:
        job = create_job(catalog, "delete_run", dict(run_id="a" * 32))
        job_state(catalog, job, state="failed", code="RUN_DELETE_FAILED")
    client.app.state.pipeline.store = RunStore(settings.data_dir / "different")
    response = client.post(f"/library/maintenance/{job}/retry", json=dict(confirmed=True))
    assert response.status_code == 422
    assert response.json()["error_code"] == "MAINTENANCE_REQUEST_INVALID"
    with Catalog(settings.data_dir) as catalog:
        assert (
            catalog._connection.execute("SELECT count(*) FROM maintenance_jobs").fetchone()[0] == 1
        )
    assert not RunStore(settings.data_dir / "app-runs").is_deleted("a" * 32)
