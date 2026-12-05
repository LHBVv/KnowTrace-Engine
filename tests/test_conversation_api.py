"""Conversation endpoints with real task ownership/SQLite and synthetic retrieval/models."""

import json
import sys
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_agent_runtime import pipe as pipe_fixture
from test_library import until
from test_qa_api import FakeGateway, FakeWorker
from test_qa_tasks import BoundedGateway, application, settled, submit

from kb_agent.api.app import create_app
from kb_agent.management.library import LibraryService
from kb_agent.qa.conversations import ConversationService
from kb_agent.storage.catalog import Catalog
from kb_agent.storage.conversations import ConversationStore
from kb_agent.storage.database import StorageError

pipe = pipe_fixture


class MemoryGateway(BoundedGateway):
    def measure_bounded(self, payload, **control):
        from kb_agent.llm.gateway import GatewayError

        if control["cancelled"]():
            raise GatewayError("LLM_CANCELLED")
        return dict(input_tokens=100, output_budget=payload["max_tokens"])


@pytest.fixture
def session(pipe):
    settings, _ = pipe
    app, worker, gateway, _ = application(
        pipe, library=LibraryService(settings), gateway=MemoryGateway()
    )
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        until(lambda: client.get("/ready").json().get("ready"))
        yield client, app, gateway


def create(client, **kwargs):
    response = client.post("/conversations", json=dict(title="自编会话", **kwargs))
    assert response.status_code == 201, response.text
    return response.json()


def test_task_binding_authorized_history_and_reopened_service(session):
    client, app, gateway = session
    assert client.get("/ready").json()["conversations"] == {"enabled": True}
    c = create(client, project_scope="范围甲", topic="对象甲", constraints="仅比较最新版")
    rid = submit(client, conversation_id=c["conversation_id"])
    result = settled(client, rid)
    assert result["state"] == "completed"
    detail = client.get("/conversations/" + c["conversation_id"])
    assert detail.status_code == 200, detail.text
    turns = detail.json()["turns"]
    assert len(turns) == 1 and turns[0]["result"] == result["result"]
    assert not turns[0]["source_review_required"]
    # A new service instance has no reliance on the bounded in-memory task list.
    reopened = ConversationService(app.state.pipeline, app.state.library)
    assert reopened.detail(c["conversation_id"])["turns"][0]["run_id"] == rid
    assert str(app.state.pipeline.settings.data_dir) not in detail.text
    assert "sent_payload" not in detail.text
    intent = json.loads(gateway.calls[0]["messages"][1]["content"])["intent_context"]
    assert intent["topic"] == "对象甲" and intent["recent_turns"] == []
    run = app.state.pipeline.store.load(rid)
    assert run["conversation"] == {k: c[k] for k in ("conversation_id", "generation", "revision")}
    assert "conversation" not in client.get(f"/runs/{rid}/trace").json()


def test_scope_update_clear_and_delete_preserve_independent_qa(session):
    client, app, _ = session
    c = create(client, project_scope="甲")
    other = create(client, project_scope="乙")
    assert [
        x["conversation_id"]
        for x in client.get("/conversations?project_scope=甲").json()["conversations"]
    ] == [c["conversation_id"]]
    route = "/conversations/" + c["conversation_id"]
    edited = client.patch(
        route, json=dict(revision=0, title="新标题", topic="新对象", constraints="新约束")
    )
    assert edited.status_code == 200
    assert client.patch(route, json=dict(revision=0, title="旧页面覆盖")).status_code == 409
    assert (
        client.patch(route, json=dict(revision=1, title="x", project_scope="乙")).status_code == 422
    )
    rid = submit(client, conversation_id=c["conversation_id"])
    assert settled(client, rid)["state"] == "completed"
    assert client.post(route + "/clear", json=dict(revision=1)).status_code == 200
    assert client.get(route).json()["turns"] == []
    assert app.state.pipeline.result(rid)["request_id"] == rid
    assert client.get("/conversations/" + other["conversation_id"]).json()["turns"] == []
    rid2 = submit(client, conversation_id=c["conversation_id"])
    assert settled(client, rid2)["state"] == "completed"
    assert client.request("DELETE", route, json=dict(revision=2)).status_code == 200
    assert client.get(route).status_code == 404
    assert app.state.pipeline.store.is_deleted(rid2)
    assert not app.state.pipeline.store.is_deleted(rid)


def test_deleted_source_hides_question_answer_and_quote(session):
    client, app, _ = session
    c = create(client)
    rid = submit(client, conversation_id=c["conversation_id"])
    assert settled(client, rid)["state"] == "completed"
    run = app.state.pipeline.store.load(rid)
    source_id = run["sent_catalog"][0]["metadata"]["source_id"]
    with Catalog(app.state.pipeline.settings.data_dir) as catalog:
        catalog._connection.execute("UPDATE documents SET deleted=1 WHERE doc_id=?", (source_id,))
        catalog._connection.commit()
    result = client.get("/conversations/" + c["conversation_id"])
    assert result.status_code == 200
    row = result.json()["turns"][0]
    assert row["error_code"] == "CONVERSATION_HISTORY_UNAVAILABLE"
    assert not {"question", "result", "source_review_required"} & row.keys()


@pytest.mark.parametrize(
    "damage", ["null_binding", "list_binding", "missing_question", "boolean_generation"]
)
def test_corrupt_turn_does_not_hide_other_authorized_turns(session, damage):
    client, app, _ = session
    c = create(client)
    rid = submit(client, conversation_id=c["conversation_id"])
    assert settled(client, rid)["state"] == "completed"
    ids = [rid]
    run = app.state.pipeline.store.load(rid)
    if damage == "null_binding":
        run["conversation"] = None
    elif damage == "list_binding":
        run["conversation"] = []
    elif damage == "missing_question":
        del run["question"]
    else:
        run["conversation"]["generation"] = False
    app.state.pipeline.store.save(run)
    rid = submit(client, conversation_id=c["conversation_id"])
    assert settled(client, rid)["state"] == "completed"
    ids.append(rid)
    response = client.get("/conversations/" + c["conversation_id"])
    assert response.status_code == 200, response.text
    turns = response.json()["turns"]
    assert turns[0]["error_code"] == "CONVERSATION_HISTORY_UNAVAILABLE"
    assert "question" not in turns[0] and "result" not in turns[0]
    assert turns[1]["result"]["request_id"] == ids[1]


def test_missing_conversation_rejected_before_model_and_activity_released(session):
    client, app, gateway = session
    response = client.post("/qa/tasks", json=dict(question="自编问题", conversation_id=uuid4().hex))
    assert response.status_code == 404
    assert not gateway.calls and not app.state.pipeline.busy
    assert create(client)


@pytest.mark.parametrize("mode", ["invalid_id", "storage_failure"])
def test_failed_answer_or_memory_save_does_not_add_turn(session, monkeypatch, mode):
    client, app, gateway = session
    c = create(client)
    if mode == "invalid_id":
        gateway.mode = "invalid_id"
    else:

        def failed(*args, **kwargs):
            raise StorageError("STORAGE_FAILED")

        monkeypatch.setattr(ConversationStore, "append", failed)
    rid = submit(client, conversation_id=c["conversation_id"])
    assert settled(client, rid)["state"] == "failed"
    assert client.get("/conversations/" + c["conversation_id"]).json()["turns"] == []
    assert app.state.pipeline.store.load(rid)["state"] == "failed"


def test_active_question_blocks_conversation_changes_and_cancel_has_no_turn(pipe):
    settings, _ = pipe
    gateway = MemoryGateway(pause="preflight")
    app, _, _, _ = application(pipe, gateway=gateway, library=LibraryService(settings))
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        until(lambda: client.get("/ready").json().get("ready"))
        c = create(client)
        rid = submit(client, conversation_id=c["conversation_id"])
        assert gateway.entered.wait(5)
        assert (
            client.post(
                "/conversations/" + c["conversation_id"] + "/clear", json=dict(revision=0)
            ).status_code
            == 429
        )
        client.post(f"/qa/tasks/{rid}/cancel", json={})
        assert settled(client, rid)["state"] == "cancelled"
        assert client.get("/conversations/" + c["conversation_id"]).json()["turns"] == []


@pytest.mark.parametrize(
    "body",
    [
        {"title": " "},
        {"title": "x", "run_id": "a" * 32},
        {"title": "x", "topic": "x" * 201},
        {"title": "x", "source_path": "C:/private"},
    ],
)
def test_invalid_creation_has_no_persistence(session, body):
    client, _, _ = session
    assert client.post("/conversations", json=body).status_code == 422
    assert client.get("/conversations").json()["conversations"] == []


def test_synthetic_compatibility_app_does_not_expose_conversations(tmp_path):
    from kb_agent.config import LocalSettings

    app = create_app(LocalSettings(data_dir=tmp_path), worker=FakeWorker(), gateway=FakeGateway())
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        assert client.get("/conversations").status_code == 503
        assert client.post("/conversations", json=dict(title="x")).status_code == 503
    assert not (tmp_path / "storage/metadata.sqlite3").exists()


@pytest.mark.parametrize("method", ["PATCH", "DELETE"])
@pytest.mark.parametrize(
    "violation,expected", [("size", 413), ("media_type", 415), ("origin", 403)]
)
def test_new_mutations_use_bounded_same_origin_json(session, method, violation, expected):
    client, _, _ = session
    c = create(client)
    route = "/conversations/" + c["conversation_id"]
    body = dict(revision=0, **({"title": "changed"} if method == "PATCH" else {}))
    headers = {"Content-Type": "application/json"}
    content = json.dumps(body)
    if violation == "size":
        content = " " * 8193 + content
    elif violation == "media_type":
        headers["Content-Type"] = "text/plain"
    else:
        headers["Origin"] = "https://untrusted.invalid"
    response = client.request(method, route, content=content, headers=headers)
    assert response.status_code == expected
    assert client.get(route).json()["title"] == c["title"]
    assert client.get(route).json()["revision"] == 0
