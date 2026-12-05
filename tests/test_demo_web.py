"""The screenshot demo runs real citation routes with isolated fictional dependencies."""

import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from demo_web import PARTIAL_QUESTION, QUESTION, create_demo_app


def test_demo_answers_and_frozen_citations_are_explicitly_synthetic(tmp_path):
    with TestClient(create_demo_app(tmp_path), base_url="http://127.0.0.1:8765") as client:
        # Startup initializes in a thread; readiness is the gate for accepting questions.
        deadline = time.monotonic() + 5
        while not client.get("/ready").json()["ready"]:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert client.get("/ready").json()["demo"] == "synthetic-financial-v1"
        result = client.post("/qa", json={"question": QUESTION})
        assert result.status_code == 200, result.text
        answer = result.json()
        assert answer["status"] == "supported" and len(answer["claims"]) == 2
        for claim in answer["claims"]:
            citation = claim["citations"][0]
            url = f"/runs/{answer['request_id']}/citations/{citation['evidence_id']}"
            original = client.get(url).json()
            assert "自编" in original["source"]["source"]
            assert "完全自编" in original["supporting_quote"]
            assert original["source"]["page"] in {10, 12}
        partial = client.post("/qa", json={"question": PARTIAL_QUESTION}).json()
        assert partial["status"] == "supported" and partial["missing_info"]
        unknown = client.post("/qa", json={"question": "示例科技的研发费用是多少？"}).json()
        assert unknown["status"] == "insufficient" and not unknown["claims"]
