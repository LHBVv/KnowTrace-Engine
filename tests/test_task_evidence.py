"""#96 (engine side): the evidence found is shown while the answer is still written."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fastapi.testclient import TestClient
from test_agent_runtime import pipe  # noqa: F401  (fixture)
from test_library import until
from test_qa_api import FakeGateway

from kb_agent.api.app import create_app
from kb_agent.qa.pipeline import evidence_preview
from kb_agent.qa.tasks import RequestControl


def row(identifier, parent, **meta):
    return dict(id=identifier, parent_evidence_id=parent, metadata=meta)


def test_one_preview_per_evidence_item_with_its_place_only():
    catalog = [
        row(
            "E1.S1", "E1", source="甲.pdf", location="第 3 页", page=3, source_path="C:/私有/甲.pdf"
        ),
        row("E1.S2", "E1", source="甲.pdf", location="第 3 页", page=3),
        row("E2.S1", "E2", source="乙.docx", location="第 2 段"),
        row("W1.S1", "W1", source_type="web", url="https://example.com/a", location="网页"),
    ]
    assert evidence_preview(catalog) == [
        dict(evidence_id="E1", source="甲.pdf", location="第 3 页", page=3),
        dict(evidence_id="E2", source="乙.docx", location="第 2 段", page=None),
        dict(evidence_id="W1", source="https://example.com/a", location="网页", page=None),
    ]
    assert "私有" not in json.dumps(evidence_preview(catalog), ensure_ascii=False)


def test_a_task_view_carries_the_preview_once_ready():
    control = RequestControl("fixed")
    assert control.view()["evidence"] == []
    control.evidence_ready([dict(evidence_id="E1", source="甲.pdf", location="第 3 页", page=3)])
    assert control.view()["evidence"][0]["evidence_id"] == "E1"


def test_a_task_shows_where_its_answer_looks(pipe):  # noqa: F811
    settings, start = pipe
    with TestClient(
        create_app(settings, worker=start(), gateway=FakeGateway(), corpus="library"),
        base_url="http://127.0.0.1:8765",
    ) as client:
        until(lambda: client.get("/ready").status_code == 200)
        task = client.post("/qa/tasks", json={"question": "库存 AX-17 规则", "strategy": "fixed"})
        assert task.status_code == 202, task.text
        identifier = task.json()["task_id"]
        until(lambda: client.get(f"/qa/tasks/{identifier}").json()["state"] == "completed")
        done = client.get(f"/qa/tasks/{identifier}").json()
        assert done["evidence"] and done["evidence"][0]["evidence_id"] == "E1"
        assert done["result"]["claims"][0]["evidence_ids"][0].startswith("E1")
        assert str(settings.data_dir) not in json.dumps(done["evidence"], ensure_ascii=False)
