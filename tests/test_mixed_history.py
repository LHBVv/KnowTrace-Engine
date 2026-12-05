"""Closed-session mixed history: synthetic snapshots, no DNS/HTTP/key/model I/O."""

import socket
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_agent_network import call, local_read, read_web, web_hits
from test_agent_network import engine as engine_fixture
from test_agent_network import library as library_fixture
from test_agent_network import mixed as mixed_fixture
from test_mixed_evidence import answer, finish
from test_qa_api import FakeGateway, FakeWorker

from kb_agent.api.app import create_app
from kb_agent.api.models import AnswerResponse, CitationLookupResponse
from kb_agent.network.control import WebError
from kb_agent.network.credentials import EnvCredential
from kb_agent.network.policy import NetworkPolicy
from kb_agent.network.service import NetworkService
from kb_agent.network.snapshots import SnapshotRef
from kb_agent.qa.library_access import LibraryAccess
from kb_agent.qa.mixed_access import _project_answer, requires_mixed_access
from kb_agent.qa.pipeline import PipelineError, QAPipeline
from kb_agent.storage.catalog import Catalog
from kb_agent.storage.qa_runs import RunStore

engine, library, mixed = engine_fixture, library_fixture, mixed_fixture


@pytest.fixture(autouse=True)
def no_external_io(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("History must not send requests, load models or read credentials")

    connect = socket.socket.connect

    def loopback_only(sock, address):
        if not isinstance(address, tuple) or address[0] not in {"127.0.0.1", "::1"}:
            forbidden()
        return connect(sock, address)

    monkeypatch.setattr(socket.socket, "connect", loopback_only)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(EnvCredential, "read_for_request", forbidden)
    monkeypatch.setattr("kb_agent.network.backend.NetworkBackend.search", forbidden)


@pytest.fixture
def saved(mixed, library):
    owners = []

    def create(*, web=True, local=True, failure=False, redirect=False):
        owner = mixed()
        contexts = []
        if redirect:
            from dataclasses import replace

            from kb_agent.network.provider import SearchHit

            owner.backend.hits = (SearchHit("公开跳转", "https://www.cninfo.com.cn/original"),)
            original_fetch = owner.backend.fetch

            def redirected(url, allowed, run_id, control):
                ref = original_fetch(url, allowed, run_id, control)
                store = owner.network._snapshots
                page = store.load(ref, allowed, control)
                return store.save(
                    run_id,
                    replace(page, final_url="https://www.sse.com.cn/final"),
                    allowed,
                    control,
                )

            owner.backend.fetch = redirected
        if web:
            contexts.append(read_web(owner, web_hits(owner)[0], start=11, max_chars=37))
        if local:
            contexts.append(local_read(owner))
        if failure:
            owner.backend.search_error = "WEB_SERVICE_LIMIT"
            call(owner, "web_search", query_id="Q2" if web else "Q1")
        seal = finish(owner, contexts)
        value = seal.value()
        if value["catalog"]:
            payload = seal.build_payload("自编历史问题", "synthetic-local")
            response = answer([r["id"] for r in value["catalog"]][:3])
            resolved = seal.resolve_answer(response, payload)
        else:
            payload = response = None
            resolved = dict(
                status="insufficient",
                claims=[],
                missing_info=["没有可用证据。"],
                reference_check="not_applicable",
                semantic_review="pending",
            )
        public, citations = _project_answer(owner.network.run_id, value, resolved)
        run = dict(
            request_id=owner.network.run_id,
            snapshot_id=value["snapshot_id"],
            corpus="library",
            corpus_id=value["corpus_id"],
            state="completed",
            question="自编历史问题",
            qa_mode="agent",
            trace=[],
            mixed_evidence=value,
            sent_catalog=deepcopy(value["catalog"]),
            sent_payload=payload,
            raw_response=response,
            answer=public,
            citations=citations,
        )
        if not value["catalog"]:
            del run["sent_payload"], run["raw_response"]
        store = RunStore(owner.root / "app-runs")
        store.save(run)
        owner.session.close()
        network = NetworkService(owner.root, key_env="KNOWTRACE_TEST_SEARCH_KEY")
        network.configure(network.state()["revision"], NetworkPolicy(enabled=True))
        worker, gateway = FakeWorker(), FakeGateway()
        pipeline = QAPipeline(
            worker,
            gateway,
            store,
            library[0],
            corpus="library",
            library_access=LibraryAccess(library[0]),
            network=network,
        )
        item = SimpleNamespace(
            owner=owner,
            run=run,
            store=store,
            network=network,
            pipeline=pipeline,
            worker=worker,
            gateway=gateway,
            settings=library[0],
        )
        owners.append(item)
        return item

    yield create
    for item in owners:
        item.network.close()


def deny_all(item, code="WEB_ACCESS_BLOCKED"):
    identifier = item.run["request_id"]
    for method in (
        lambda: item.pipeline.result(identifier),
        lambda: item.pipeline.citation(identifier, "E1.S1"),
        lambda: item.pipeline.trace(identifier),
        lambda: item.pipeline.process(identifier),
    ):
        with pytest.raises(PipelineError, match=code):
            method()
    assert not item.worker.calls and not item.gateway.calls


@pytest.mark.parametrize("web,local", [(True, True), (True, False), (False, True)])
def test_history_after_close_and_service_restart_has_independent_authority(saved, web, local):
    item = saved(web=web, local=local, failure=not web)
    identifier = item.run["request_id"]
    result = item.pipeline.result(identifier)
    AnswerResponse.model_validate(result)
    citation = item.pipeline.citation(identifier, "E1.S1")
    CitationLookupResponse.model_validate(citation)
    assert citation["supporting_quote"] == item.run["sent_catalog"][0]["text"]
    assert citation["review_required"] is False
    assert item.pipeline.trace(identifier)["state"] == "completed"
    assert not {"snapshot_sha256", "run_id", "source_path"} & set(citation["source"])
    with pytest.raises(PipelineError, match="WEB_PROCESS_UNAVAILABLE"):
        item.pipeline.process(identifier)
    item.network.close()
    item.network = NetworkService(item.owner.root, key_env="KNOWTRACE_TEST_SEARCH_KEY")
    item.pipeline.network = item.network
    assert item.pipeline.result(identifier) == result
    assert not item.worker.calls and not item.gateway.calls


@pytest.mark.parametrize(
    "change", ["disable", "deny_host", "remove_host", "unavailable", "corrupt_settings"]
)
def test_current_web_policy_is_required_for_all_historical_surfaces(saved, change):
    item = saved()
    if change == "disable":
        policy = NetworkPolicy()
    elif change == "deny_host":
        policy = NetworkPolicy(enabled=True, denied_domains=("www.sse.com.cn",))
    else:
        policy = NetworkPolicy(enabled=True, allowed_domains=("www.cninfo.com.cn",))
    if change == "unavailable":
        item.pipeline.network = None
    elif change == "corrupt_settings":
        item.network._valid = False
    else:
        item.network.configure(item.network.state()["revision"], policy)
    deny_all(item)


def test_reader_checks_original_and_final_domains_and_run_identity(saved):
    item = saved()
    reader = item.network.historical_reader(item.run["request_id"])
    meta = item.run["sent_catalog"][0]["metadata"]
    ref = SnapshotRef(meta["run_id"], meta["snapshot_id"], meta["snapshot_sha256"])
    assert reader.read_snapshot(ref).final_url == meta["url"]
    with pytest.raises(WebError, match="WEB_ACCESS_BLOCKED"):
        item.network.historical_reader("f" * 32).read_snapshot(ref)
    item.network.configure(item.network.state()["revision"], NetworkPolicy(enabled=True))
    with pytest.raises(WebError, match="WEB_ACCESS_BLOCKED"):
        reader.read_snapshot(ref)  # Even unchanged settings invalidate an in-flight read.


def test_local_revocation_blocks_the_whole_mixed_answer(saved, library):
    item = saved()
    with Catalog(library[0].data_dir) as catalog:
        catalog._connection.execute(
            "UPDATE documents SET deleted=1 WHERE doc_id=?", (library[3].records()[0]["doc_id"],)
        )
        catalog._connection.commit()
    deny_all(item, "LIBRARY_ACCESS_BLOCKED")


@pytest.mark.parametrize(
    "change",
    [
        "snapshot_bytes",
        "snapshot_missing",
        "range",
        "text",
        "url",
        "fetched_at",
        "published_at",
        "page_truncated",
        "snapshot_id",
        "snapshot_sha256",
        "cross_run",
        "source_type",
        "mixed_absent",
        "catalog_order",
        "evidence",
        "payload",
        "answer",
        "citation",
        "failed",
    ],
)
def test_tampered_or_incomplete_record_never_returns_partial_history(saved, change):
    item = saved()
    run = item.run
    row = run["mixed_evidence"]["catalog"][0]
    meta = row["metadata"]
    path = item.owner.root / "snapshots" / meta["run_id"] / (meta["snapshot_id"] + ".json")
    if change == "snapshot_bytes":
        path.write_text("{}", encoding="utf-8")
    elif change == "snapshot_missing":
        path.unlink()
    elif change == "range":
        row["start"] = True
    elif change == "text":
        row["text"] = "伪造"
    elif change in {"url", "fetched_at", "published_at", "snapshot_id", "snapshot_sha256"}:
        meta[change] = "forged"
    elif change == "page_truncated":
        meta[change] = 0
    elif change == "cross_run":
        run["request_id"] = "f" * 32
    elif change == "source_type":
        meta["source_type"] = "local"
    elif change == "mixed_absent":
        del run["mixed_evidence"]
    elif change == "catalog_order":
        run["mixed_evidence"]["catalog"].reverse()
    elif change == "evidence":
        run["mixed_evidence"]["evidence"][0]["source"]["url"] = "forged"
    elif change == "payload":
        run["sent_payload"]["messages"][0]["content"] = "new instructions"
    elif change == "answer":
        run["answer"]["claims"][0]["text"] = "forged claim"
    elif change == "citation":
        run["citations"]["E1.S1"]["supporting_quote"] = "forged quote"
    else:
        run["state"] = "failed"
    item.store.save(run)
    deny_all(item)


def test_policy_revocation_during_snapshot_read_is_not_published(saved, monkeypatch):
    item = saved()
    from kb_agent.network.snapshots import SnapshotStore

    original = SnapshotStore.load

    def revoke(store, *args, **kwargs):
        result = original(store, *args, **kwargs)
        item.network.configure(item.network.state()["revision"], NetworkPolicy())
        return result

    monkeypatch.setattr(SnapshotStore, "load", revoke)
    deny_all(item)


@pytest.mark.parametrize("location", ["embedded", "scope", "url", "equivalent"])
def test_web_output_cannot_hide_in_an_otherwise_local_run(saved, location):
    item = saved(web=False, failure=True)
    run = item.run
    del run["mixed_evidence"]
    run["answer"].pop("source_notes")
    citation = run["answer"]["claims"][0]["citations"][0]
    if location == "embedded":
        citation["source"]["source_type"] = "web"
    elif location == "scope":
        citation["scope"] = "web_snapshot"
    elif location == "url":
        citation["source"]["url"] = "https://www.sse.com.cn/a"
    else:
        citation["equivalent_sources"] = [{"source_type": "web"}]
    assert requires_mixed_access(run)
    item.store.save(run)
    deny_all(item)


def test_api_returns_typed_plain_web_citation_then_controlled_denial(saved):
    item = saved()
    identifier = item.run["request_id"]
    with TestClient(
        create_app(
            item.settings,
            worker=item.worker,
            gateway=item.gateway,
            store=item.store,
            corpus="library",
            network=item.network,
        ),
        base_url="http://127.0.0.1:8765",
    ) as client:
        import time

        for _ in range(100):
            if client.get("/health").json()["initialized"]:
                break
            time.sleep(0.01)
        reply = client.get(f"/runs/{identifier}/citations/E1.S1")
        assert reply.status_code == 200, reply.text
        assert reply.json()["source"]["source_type"] == "web"
        assert reply.json()["source"]["published_at"] is None
        assert "source_path" not in reply.text and "snapshot_sha256" not in reply.text
        item.network.configure(item.network.state()["revision"], NetworkPolicy())
        for suffix in ("citations/E1.S1", "trace", "process"):
            reply = client.get(f"/runs/{identifier}/{suffix}")
            assert reply.status_code == 403 and reply.json()["error_code"] == "WEB_ACCESS_BLOCKED"
            assert "supporting_quote" not in reply.text
        assert not client.get("/ready").json()["network"]["network_qa"]


@pytest.mark.parametrize("allowed", [("www.cninfo.com.cn",), ("www.sse.com.cn",)])
def test_redirect_requires_both_original_and_final_domain_permissions(saved, allowed):
    item = saved(redirect=True)
    assert item.pipeline.result(item.run["request_id"])["status"] == "supported"
    item.network.configure(
        item.network.state()["revision"], NetworkPolicy(enabled=True, allowed_domains=allowed)
    )
    deny_all(item)


def test_deleted_local_document_blocks_mixed_web_citation_too(saved, library, engine):
    from kb_agent.storage.import_jobs import import_lock
    from kb_agent.storage.maintenance import delete_document

    item = saved()
    # Match maintenance ownership: release index readers before deleting files.
    engine.close()
    with import_lock(library[0].data_dir), Catalog(library[0].data_dir) as catalog:
        delete_document(catalog, library[3].records()[0]["doc_id"], library[0].data_dir)
    deny_all(item, "LIBRARY_ACCESS_BLOCKED")


def test_empty_completed_selection_is_explicit_insufficient_history_without_generation(saved):
    item = saved(web=False, local=False, failure=True)
    result = item.pipeline.result(item.run["request_id"])
    assert result["status"] == "insufficient" and result["claims"] == []
    assert result["reference_check"] == "not_applicable"
    assert result["source_notes"][0]["code"] == "NETWORK_INCOMPLETE"
    assert "sent_payload" not in item.run and "raw_response" not in item.run
    item.run["answer"]["status"] = "supported"
    item.store.save(item.run)
    deny_all(item)


def test_unattempted_network_query_disclosure_survives_local_answer_history(saved):
    item = saved(web=False, local=True)
    result = item.pipeline.result(item.run["request_id"])
    expected = [dict(tool="web_search", error_code="WEB_SEARCH_NOT_ATTEMPTED")]
    assert result["source_notes"] == [dict(code="NETWORK_INCOMPLETE", failures=expected)]
    assert item.run["mixed_evidence"]["network_failures"] == expected
    assert not item.owner.backend.calls


def test_late_policy_change_after_projection_remains_a_controlled_denial(saved, monkeypatch):
    item = saved()
    from kb_agent.qa.mixed_access import MixedHistory

    original = MixedHistory.check
    count = [0]

    def late(view):
        count[0] += 1
        if count[0] == 2:
            item.network.configure(item.network.state()["revision"], NetworkPolicy())
        return original(view)

    monkeypatch.setattr(MixedHistory, "check", late)
    with pytest.raises(PipelineError, match="WEB_ACCESS_BLOCKED"):
        item.pipeline.citation(item.run["request_id"], "E1.S1")


def test_model_call_records_are_not_answer_data():
    # #22 keeps each model request in run["model_calls"]: an agent's action schema names
    # "tool" (a dict there) and "url" properties of its own, neither output nor web evidence.
    schema = {
        "$defs": {
            "FetchAction": {
                "properties": {
                    "tool": {"const": "fetch_page", "type": "string"},
                    "url": {"type": "string"},
                }
            }
        }
    }
    request = dict(response_format=dict(type="json_schema", json_schema=dict(schema=schema)))
    run = dict(answer=dict(claims=[]), model_calls=[dict(stage="agent_action", request=request)])
    assert requires_mixed_access(run) is False
    run["answer"]["claims"] = [dict(citations=[dict(url="https://www.sse.com.cn/a")])]
    assert requires_mixed_access(run) is True
