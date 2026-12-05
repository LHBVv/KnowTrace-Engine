"""K7 (#44) step 3: a briefing through the API, over the real fixed flow of a synthetic library."""

import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_library import until
from test_persistent_index import FakeFactory, SyntheticEmbedding, make_snapshot
from test_qa_api import FakeGateway

from kb_agent.api.app import create_app
from kb_agent.config import LocalSettings
from kb_agent.retrieval.library import LibraryRetriever
from kb_agent.retrieval.persistent import IndexStore
from kb_agent.retrieval.runtime import RetrievalRuntime

# Self-made texts; no real issuer.
TEXTS = (
    "自编公司2025年营业收入55亿元，上年44亿元。",
    "自编公司2025年归属于上市公司股东的净利润8亿元。",
    "自编公司经营活动产生的现金流量净额6亿元。",
    "自编公司年度报告提示的主要风险是原材料价格波动。",
)


def client_for(tmp_path, monkeypatch):
    settings = LocalSettings(data_dir=tmp_path, rerank_enabled=False)
    embedding = SyntheticEmbedding()
    indexes = IndexStore(tmp_path, client_factory=FakeFactory())
    indexes.build(make_snapshot(tmp_path, embedding, texts=TEXTS), embedding).close()
    monkeypatch.setattr("kb_agent.qa.pipeline.model_fingerprint", lambda *a: embedding.fingerprint)
    retriever = LibraryRetriever(settings, embedder=embedding, indexes=indexes)
    worker = RetrievalRuntime(
        settings, corpus="library", factory=lambda _: retriever, timeout_seconds=8
    )
    gateway = FakeGateway()
    app = create_app(settings, worker=worker, gateway=gateway, corpus="library")
    return TestClient(app, base_url="http://127.0.0.1:8765"), gateway


def test_a_briefing_runs_waits_for_review_and_every_sentence_is_cited(tmp_path, monkeypatch):
    client, gateway = client_for(tmp_path, monkeypatch)
    with client:
        until(lambda: client.get("/ready").status_code == 200)
        started = client.post("/reports", json=dict(company="自编公司", year=2025))
        assert started.status_code == 202, started.text
        report_id = started.json()["report_id"]
        until(lambda: client.get(f"/reports/{report_id}").json()["state"] != "running")
        waiting = client.get(f"/reports/{report_id}").json()
        assert waiting["state"] == "awaiting_review", waiting
        assert len(waiting["review"]["sections"]) == 4
        # One fixed-flow generation per section; no section was asked twice.
        assert len(gateway.calls) == 4
        done = client.post(f"/reports/{report_id}/review", json=dict(approved=True))
        assert done.status_code == 200, done.text
        briefing = done.json()["report"]
        assert briefing["status"] == "approved"
        sentences = [s for section in briefing["sections"] for s in section["sentences"]]
        assert sentences and all(s["citations"] for s in sentences)
        # Each section names the QA run behind it, so a sentence's source opens like any answer's.
        first = briefing["sections"][0]
        assert first["runs"] == [first["run_id"]]
        evidence_id = first["sentences"][0]["citations"][0]["evidence_id"]
        source = client.get(f"/runs/{first['run_id']}/citations/{evidence_id}")
        assert source.status_code == 200 and source.json()["evidence_id"] == evidence_id
        finished = client.get(f"/reports/{report_id}").json()
        assert finished["report"] == briefing
        # Four sections, one run and one generation call each; the fake reports no usage.
        assert finished["usage"]["runs"] == 4 and finished["usage"]["model_calls"] == 4
        assert finished["usage"]["missing_runs"] == 0 and finished["usage"]["reported_calls"] == 0
        page = client.get(f"/reports/{report_id}/markdown")
        assert page.status_code == 200 and page.headers["content-type"].startswith("text/markdown")
        assert page.text.startswith("# 自编公司2025年简报") and "## 出处" in page.text
        # A finished report cannot be reviewed again; an unknown one is not found.
        again = client.post(f"/reports/{report_id}/review", json=dict(approved=False))
        assert again.status_code == 409
        assert again.json()["error_code"] == "REPORT_NOT_AWAITING_REVIEW"
        assert client.get("/reports/missing").status_code == 404
        assert client.post("/reports/missing/review", json=dict(approved=True)).status_code == 404
        assert client.post("/reports/missing/resume", json={}).status_code == 404
        bad = client.post("/reports", json=dict(company="", year=2025))
        assert bad.status_code == 422


def test_a_failed_section_is_reported_and_the_report_resumes(tmp_path, monkeypatch):
    client, gateway = client_for(tmp_path, monkeypatch)
    original = gateway.complete_with_metadata
    state = dict(failed=False)

    def flaky(payload):
        if not state["failed"] and len(gateway.calls) == 2:
            state["failed"] = True
            from kb_agent.llm.gateway import GatewayError

            raise GatewayError("LLM_TIMEOUT")
        return original(payload)

    gateway.complete_with_metadata = flaky
    with client:
        until(lambda: client.get("/ready").status_code == 200)
        report_id = client.post("/reports", json=dict(company="自编公司")).json()["report_id"]
        until(lambda: client.get(f"/reports/{report_id}").json()["state"] != "running")
        failed = client.get(f"/reports/{report_id}").json()
        assert failed["state"] == "failed" and failed["error_code"] == "LLM_TIMEOUT", failed
        assert failed["next"] == ["write"]
        assert client.post(f"/reports/{report_id}/resume", json={}).status_code == 202
        until(lambda: client.get(f"/reports/{report_id}").json()["state"] != "running")
        assert client.get(f"/reports/{report_id}").json()["state"] == "awaiting_review"
        assert len(gateway.calls) == 4  # the two finished sections were not asked again


def test_an_outline_pause_through_the_api(tmp_path, monkeypatch):
    client, gateway = client_for(tmp_path, monkeypatch)
    with client:
        until(lambda: client.get("/ready").status_code == 200)
        body = dict(company="自编公司", year=2025, review_outline=True)
        report_id = client.post("/reports", json=body).json()["report_id"]
        until(lambda: client.get(f"/reports/{report_id}").json()["state"] != "running")
        paused = client.get(f"/reports/{report_id}").json()
        assert paused["state"] == "awaiting_outline" and not gateway.calls
        early_page = client.get(f"/reports/{report_id}/markdown")
        assert early_page.status_code == 409
        assert early_page.json()["error_code"] == "REPORT_NOT_COMPLETED"
        sections = paused["review"]["sections"][:3]
        bad = [dict(s, ask="是否值得买入") for s in sections]
        refused = client.post(
            f"/reports/{report_id}/outline", json=dict(approved=True, sections=bad)
        )
        assert (
            refused.status_code == 422 and refused.json()["error_code"] == "REPORT_OUTLINE_INVALID"
        )
        early = client.post(f"/reports/{report_id}/review", json=dict(approved=True))
        assert early.status_code == 409
        approved = client.post(
            f"/reports/{report_id}/outline", json=dict(approved=True, sections=sections)
        )
        assert approved.status_code == 202
        until(lambda: client.get(f"/reports/{report_id}").json()["state"] != "running")
        assert client.get(f"/reports/{report_id}").json()["state"] == "awaiting_review"
        assert len(gateway.calls) == 3


def test_a_comparison_through_the_api(tmp_path, monkeypatch):
    client, gateway = client_for(tmp_path, monkeypatch)
    with client:
        until(lambda: client.get("/ready").status_code == 200)
        same = client.post("/reports", json=dict(company="自编公司", peers=["自编公司"]))
        assert same.status_code == 422 and same.json()["error_code"] == "REPORT_PEERS_INVALID"
        body = dict(company="自编公司", year=2025, peers=["自编二公司"])
        report_id = client.post("/reports", json=body).json()["report_id"]
        until(lambda: client.get(f"/reports/{report_id}").json()["state"] != "running")
        waiting = client.get(f"/reports/{report_id}").json()
        assert waiting["state"] == "awaiting_review", waiting
        # Four sections, once for each company: eight fixed-flow generations.
        assert [s["company"] for s in waiting["review"]["sections"]][:2] == [
            "自编公司",
            "自编二公司",
        ]
        assert len(gateway.calls) == 8
        client.post(f"/reports/{report_id}/review", json=dict(approved=True))
        page = client.get(f"/reports/{report_id}/markdown").text
        assert page.startswith("# 自编公司、自编二公司2025年对比简报")
        usage = client.get(f"/reports/{report_id}").json()["usage"]
        assert usage["runs"] == 8 and usage["missing_runs"] == 0
