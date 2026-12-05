"""Navigation recovery reads the saved run, never resubmits or revives old registries."""

import json
import threading

import pytest
from fastapi.testclient import TestClient
from test_conversation_api import MemoryGateway
from test_library import until
from test_qa_tasks import BoundedGateway, application, settled, submit
from test_qa_tasks import pipe as pipe_fixture

from kb_agent.management.library import LibraryService
from kb_agent.qa.tasks import QuestionTasks
from kb_agent.storage.database import StorageError
from kb_agent.storage.import_jobs import import_lock

pipe = pipe_fixture


def test_recovery_during_retrieval_reads_initial_record_before_evidence_is_saved(pipe, monkeypatch):
    app, _, _, _ = application(pipe, gateway=BoundedGateway())
    pipeline = app.state.question_tasks.pipeline
    entered, release = threading.Event(), threading.Event()
    original = pipeline._retrieve

    def paused(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(pipeline, "_retrieve", paused)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        until(lambda: client.get("/ready").status_code == 200)
        identifier = submit(client)
        assert entered.wait(3)
        try:
            with import_lock(pipeline.settings.data_dir):
                busy = client.get(f"/qa/tasks/{identifier}/question")
                assert busy.status_code == 429
                assert busy.json()["error_code"] == "QA_BUSY"
            body = client.get(f"/qa/tasks/{identifier}/question")
            assert body.status_code == 200, body.text
            assert body.json()["ready"]
        finally:
            release.set()
        assert settled(client, identifier)["state"] == "completed"


def test_active_question_read_is_separate_from_metadata_and_requires_saved_body(pipe):
    gateway = BoundedGateway(pause="preflight")
    app, _, _, _ = application(pipe, gateway=gateway)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        until(lambda: client.get("/ready").status_code == 200)
        identifier = submit(client)
        assert gateway.entered.wait(3)
        metadata = client.get("/qa/tasks").json()
        assert metadata["task"]["task_id"] == identifier
        assert "question" not in json.dumps(metadata)
        assert metadata["task"]["result"] is None
        body = client.get(f"/qa/tasks/{identifier}/question").json()
        assert body == dict(
            task_id=identifier, ready=True, question="自编库存 AX-17 要求", conversation_id=None
        )
        tasks = app.state.question_tasks
        run = tasks.pipeline.store.load(identifier)
        tasks.pipeline.store.save({**run, "question": "另一个问题"})
        assert client.get(f"/qa/tasks/{identifier}/question").status_code == 404
        client.post(f"/qa/tasks/{identifier}/cancel", json={})
        assert settled(client, identifier)["state"] == "cancelled"


@pytest.mark.parametrize("action", ["clear", "delete"])
def test_completed_recovery_respects_conversation_mutations_and_registry_lifetime(
    pipe, action, monkeypatch
):
    app, _, gateway, _ = application(pipe, library=LibraryService(pipe[0]), gateway=MemoryGateway())
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        until(lambda: client.get("/ready").status_code == 200)
        conversation = client.post("/conversations", json={"title": "自编设备"}).json()
        identifier = submit(client, conversation_id=conversation["conversation_id"])
        assert settled(client, identifier)["state"] == "completed"
        tasks = app.state.question_tasks
        original = tasks.pipeline.library_access.historical

        def check_lock(run):
            with pytest.raises(StorageError, match="IMPORT_BUSY"):
                with import_lock(tasks.pipeline.settings.data_dir):
                    pytest.fail("mutation lock must remain held across source checks")
            return original(run)

        monkeypatch.setattr(tasks.pipeline.library_access, "historical", check_lock)
        assert client.get(f"/qa/tasks/{identifier}/question").json()["ready"]
        monkeypatch.setattr(tasks.pipeline.library_access, "historical", original)
        route = f"/conversations/{conversation['conversation_id']}"
        response = (
            client.post(route + "/clear", json={"revision": 0})
            if action == "clear"
            else client.request("DELETE", route, json={"revision": 0})
        )
        assert response.status_code == 200, response.text
        assert client.get(f"/qa/tasks/{identifier}/question").status_code in {404, 409}
        assert QuestionTasks(tasks.pipeline).latest() is None
        assert len(gateway.calls) == 1
