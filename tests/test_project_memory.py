"""#42 (B): project memory, saved by the user, copied into new conversations of its scope."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_conversation_api import create
from test_conversation_api import pipe as pipe_fixture
from test_conversation_api import session as session_fixture
from test_qa_tasks import settled, submit

from kb_agent.storage.database import StorageError
from kb_agent.storage.project_memory import FILE, ProjectMemory

pipe, session = pipe_fixture, session_fixture
SAVED = "金额用亿元；默认合并报表"


def test_the_store_creates_replaces_and_deletes_by_revision(tmp_path):
    memory = ProjectMemory(tmp_path)
    assert memory.get("甲") == dict(project_scope="甲", constraints="", revision=0, updated_at=None)
    first = memory.save("甲", 0, constraints=SAVED)
    assert (first["constraints"], first["revision"]) == (SAVED, 1)
    with pytest.raises(StorageError, match="CONVERSATION_CHANGED"):
        memory.save("甲", 0, constraints="另一份")  # A stale writer cannot overwrite.
    assert memory.save("甲", 1, constraints="只用合并报表")["revision"] == 2
    assert memory.get("乙")["revision"] == 0  # Scopes are separate.
    with pytest.raises(StorageError, match="CONVERSATION_CHANGED"):
        memory.delete("甲", 1)
    assert memory.delete("甲", 2) == dict(deleted=True, project_scope="甲")
    with pytest.raises(StorageError, match="CONVERSATION_NOT_FOUND"):
        memory.delete("甲", 2)
    with pytest.raises(StorageError, match="CONVERSATION_INVALID"):
        memory.save("甲", 0, constraints="   ")


@pytest.mark.parametrize(
    "damage", ["not json", '{"version": 2, "scopes": {}}', '{"version": 1, "scopes": []}']
)
def test_a_damaged_file_fails_closed(tmp_path, damage):
    (tmp_path / FILE).write_text(damage, encoding="utf-8")
    with pytest.raises(StorageError, match="CONVERSATION_STORAGE_FAILED"):
        ProjectMemory(tmp_path).get("甲")


def test_new_conversations_start_from_a_copy_of_the_project_memory(session):
    client, app, _ = session
    empty = client.get("/project-memory", params=dict(project_scope="甲")).json()
    assert empty == dict(project_scope="甲", constraints="", revision=0, updated_at=None)
    saved = client.post(
        "/project-memory", json=dict(project_scope="甲", constraints=SAVED, revision=0)
    ).json()
    assert (saved["constraints"], saved["revision"]) == (SAVED, 1)
    inherited = create(client, project_scope="甲")
    assert inherited["constraints"] == SAVED
    assert create(client, project_scope="甲", constraints="")["constraints"] == ""  # Explicit.
    assert create(client, project_scope="乙")["constraints"] == ""  # Other scope.
    # A copy: editing the memory leaves the existing conversation as it was.
    client.post(
        "/project-memory", json=dict(project_scope="甲", constraints="只看母公司", revision=1)
    )
    detail = client.get("/conversations/" + inherited["conversation_id"]).json()
    assert detail["constraints"] == SAVED
    # The copied text reaches the model as the conversation's constraints, nothing else.
    run_id = submit(client, conversation_id=inherited["conversation_id"], question="自编库存要求")
    assert settled(client, run_id)["state"] == "completed"
    first = submit(client, conversation_id=inherited["conversation_id"], question="它呢？")
    assert settled(client, first)["state"] == "completed"
    sent = app.state.pipeline.store.load(first)["sent_payload"]["messages"][1]["content"]
    assert json.loads(sent)["intent_context"]["constraints"] == SAVED


def test_the_api_reports_conflicts_and_keeps_the_json_guard(session):
    client, _, _ = session
    body = dict(project_scope="甲", constraints=SAVED, revision=0)
    assert client.post("/project-memory", json=body).status_code == 200
    assert client.post("/project-memory", json=body).status_code == 409
    assert (
        client.request(
            "DELETE", "/project-memory", json=dict(project_scope="甲", revision=0)
        ).status_code
        == 409
    )
    assert (
        client.request(
            "DELETE", "/project-memory", json=dict(project_scope="乙", revision=1)
        ).status_code
        == 404
    )
    raw = client.post(
        "/project-memory",
        content=json.dumps(body).encode(),
        headers={"content-type": "text/plain"},
    )
    assert raw.status_code == 415
    too_long = dict(body, constraints="长" * 1001, revision=1)
    assert client.post("/project-memory", json=too_long).status_code == 422
    deleted = client.request("DELETE", "/project-memory", json=dict(project_scope="甲", revision=1))
    assert deleted.json() == dict(deleted=True, project_scope="甲")
