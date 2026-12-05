"""Public opt-in admission through shared retrieval, synthetic web/model only."""

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_agent_runtime import pipe as pipe_fixture
from test_mixed_history import no_external_io as no_external_io_fixture
from test_mixed_pipeline import rig as rig_fixture

from kb_agent.api.app import create_app
from kb_agent.management.library import LibraryService
from kb_agent.network.credentials import EnvCredential
from kb_agent.network.policy import NetworkPolicy
from kb_agent.storage.qa_runs import RunStore

TEST_KEY_ENV = "KNOWTRACE_TEST_SEARCH_KEY"

pipe, rig, no_external_io = pipe_fixture, rig_fixture, no_external_io_fixture


def wait_for(check):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        result = check()
        if result:
            return result
        time.sleep(0.01)
    pytest.fail("Synthetic public task did not settle")


@pytest.fixture
def public(rig, monkeypatch):
    item = rig()
    item.control.close_network()
    item.control.release_network()
    monkeypatch.setenv(TEST_KEY_ENV, "synthetic-secret")
    item.network._credentials = EnvCredential(TEST_KEY_ENV)
    item.clear_search_key = lambda: monkeypatch.delenv(TEST_KEY_ENV)
    # rig owns an already-started shared retriever; the app still owns shutdown.
    monkeypatch.setattr(item.worker, "start", lambda: None)
    item.library = LibraryService(item.settings)
    item.app = create_app(
        item.settings,
        worker=item.worker,
        gateway=item.gateway,
        library=item.library,
        corpus="library",
        agent=item.pipeline.agent,
        enable_agent=True,
        network=item.network,
    )
    item.app.state.pipeline.network_agent_factory = item.pipeline.network_agent_factory
    backends = []
    backend_type = type(item.backend)

    def backend(**paths):
        value = backend_type(**paths)
        backends.append(value)
        return value

    monkeypatch.setattr("kb_agent.network.service.NetworkBackend", backend)
    item.backends = backends
    with TestClient(item.app, base_url="http://127.0.0.1:8765") as client:
        item.client = client
        wait_for(lambda: client.get("/ready").json().get("ready"))
        assert item.library._initialized and item.library._lease is not None
        yield item


def network_request(mode="local_first"):
    return dict(
        queries=["公开统计"],
        source_mode=mode,
        selected_domains=["www.cninfo.com.cn", "www.sse.com.cn"],
    )


def submit(item, p=None, **changes):
    body = dict(question="自编私有库存问题", strategy="agent")
    if p is not None:
        body["network"] = p
    body.update(changes)
    return item.client.post("/qa/tasks", json=body)


def terminal(item, identifier):
    def read():
        response = item.client.get("/qa/tasks/" + identifier)
        assert response.status_code == 200, response.text
        value = response.json()
        return value if value["state"] in {"completed", "failed", "cancelled"} else None

    return wait_for(read)


def test_missing_conversation_does_not_start_network_session(public):
    item = public
    p = network_request()
    response = submit(item, p, conversation_id="a" * 32)
    assert response.status_code == 404
    assert not item.backends and not item.gateway.calls
    assert not item.app.state.pipeline.busy


@pytest.mark.parametrize("mode", ["local_first", "balanced"])
def test_public_direct_mixed_result_and_history(public, mode):
    item = public
    assert item.client.get("/ready").json()["network"]["network_qa"]
    assert item.client.get("/network/state").json()["capabilities"]["network_qa"]
    p = network_request(mode)
    assert not item.backends and not item.gateway.calls
    started = submit(item, p)
    assert started.status_code == 202, started.text
    identifier = started.json()["task_id"]
    result = terminal(item, identifier)
    assert result["state"] == "completed", result
    assert result["result"]["status"] == "supported"
    assert len(item.backends) == 1 and item.backends[0].closed
    assert item.backends[0].calls == [
        ("search", "公开统计"),
        ("fetch", "https://www.sse.com.cn/a"),
    ]
    assert len(item.gateway.calls) == 1 and not item.network._leases
    record = item.app.state.pipeline.store.load(identifier)
    assert record["mixed_evidence"]["source_mode"] == mode
    assert "confirmation_token" not in json.dumps(record)
    assert item.client.get(f"/runs/{identifier}/citations/E1.S1").json()["scope"] == "web_snapshot"
    assert len(item.client.get(f"/runs/{identifier}/process").json()["steps"]) == 6
    assert len(item.backends) == 1  # History never recreates a search owner.


@pytest.mark.parametrize("strategy", ["fixed", "agent", None])
def test_no_network_request_uses_no_network_even_when_policy_enabled(public, strategy):
    result = (
        submit(public, strategy=strategy)
        if strategy is not None
        else public.client.post("/qa/tasks", json={"question": "自编题"})
    )
    assert result.status_code == 202
    assert terminal(public, result.json()["task_id"])["state"] == "completed"
    assert not public.backends and len(public.gateway.calls) == 1


@pytest.mark.parametrize(
    "change,code",
    [
        ("fixed", "QA_STRATEGY_INVALID"),
        ("question", "REQUEST_INVALID"),
        ("confirmation", "REQUEST_INVALID"),
        ("extra_field", "REQUEST_INVALID"),
        ("empty_queries", "REQUEST_INVALID"),
        ("blocked_query", "WEB_QUERY_BLOCKED"),
        ("domain", "WEB_DOMAIN_DENIED"),
        ("credential", "WEB_CREDENTIAL_MISSING"),
        ("gate", "QA_BUSY"),
    ],
)
def test_pre_admission_failures_do_not_start_network_or_model(public, change, code):
    item = public
    body = dict(question="自编题", strategy="agent", network=network_request())
    if change == "fixed":
        body["strategy"] = "fixed"
    elif change == "question":
        body["question"] = ""
    elif change == "confirmation":
        body["network"]["confirmed"] = True
    elif change == "extra_field":
        body["network"]["confirmation_token"] = "removed"
    elif change == "empty_queries":
        body["network"]["queries"] = []
    elif change == "blocked_query":
        body["network"]["queries"] = ["api_key=synthetic"]
    elif change == "domain":
        body["network"]["selected_domains"] = ["example.com"]
    elif change == "credential":
        item.clear_search_key()
    elif change == "gate":
        item.app.state.pipeline._busy.acquire()
    try:
        result = item.client.post("/qa/tasks", json=body)
        assert result.json()["error_code"] == code, result.text
        assert not item.backends and not item.gateway.calls
        assert not item.app.state.question_tasks._records
    finally:
        if change == "gate":
            item.app.state.pipeline._busy.release()


@pytest.mark.parametrize(
    "change,code",
    [
        ("disabled", "WEB_DISABLED"),
        ("domain", "WEB_DOMAIN_DENIED"),
        ("clear", "WEB_CREDENTIAL_MISSING"),
    ],
)
def test_current_policy_and_credentials_are_checked_at_submission(public, change, code):
    item = public
    request = network_request()
    if change == "disabled":
        item.network.configure(item.network.state()["revision"], NetworkPolicy())
    elif change == "domain":
        item.network.configure(
            item.network.state()["revision"],
            NetworkPolicy(enabled=True, allowed_domains=("www.cninfo.com.cn",)),
        )
    else:
        item.clear_search_key()
    result = submit(item, request)
    assert result.status_code == 409, result.text
    assert result.json()["error_code"] == code
    assert not item.backends and not item.gateway.calls


def test_removed_preview_routes_do_not_create_network_work(public):
    for suffix in ("", "/view", "/replace", "/cancel"):
        assert public.client.post("/network/proposals" + suffix, json={}).status_code == 404
    assert not public.backends and not public.gateway.calls


@pytest.mark.parametrize(
    "change", ["admission", "agent", "runs", "network_path", "task_owner", "unsafe_path"]
)
def test_mismatched_owner_disables_public_admission(public, change, monkeypatch):
    item = public
    p = network_request()
    pipeline = item.app.state.pipeline
    if change == "admission":
        monkeypatch.setattr(pipeline, "_network_admission", False)
    elif change == "agent":
        monkeypatch.setattr(pipeline, "agent", None)
    elif change == "runs":
        monkeypatch.setattr(pipeline, "store", RunStore(item.settings.data_dir / "other-runs"))
    elif change == "network_path":
        monkeypatch.setattr(item.network, "_directory", item.settings.data_dir / "other-network")
    elif change == "task_owner":
        monkeypatch.setattr(item.app.state.question_tasks, "network", None)
    else:
        from kb_agent.storage.database import StorageError

        def unsafe(_):
            raise StorageError("STORAGE_PATH_INVALID")

        monkeypatch.setattr("kb_agent.qa.pipeline.checked_local_path", unsafe)
    result = submit(item, p)
    assert result.json()["error_code"] == "WEB_QA_UNAVAILABLE"
    assert not item.backends and not item.gateway.calls
    if change != "task_owner":
        assert not item.client.get("/ready").json()["network"]["network_qa"]
        assert not item.client.get("/network/state").json()["capabilities"]["network_qa"]


def test_concurrent_requests_admit_one_active_task(public):
    item = public
    release = threading.Event()
    item.gateway.hook = lambda: release.wait(10)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(pool.map(lambda _: submit(item, network_request()), range(2)))
        assert sorted(r.status_code for r in responses) == [202, 429]
        accepted = next(r for r in responses if r.status_code == 202)
        denied = next(r for r in responses if r.status_code == 429)
        assert denied.json()["error_code"] == "QA_BUSY"
    finally:
        release.set()
    assert terminal(item, accepted.json()["task_id"])["state"] == "completed"
    assert len(item.backends) == len(item.gateway.calls) == 1


@pytest.mark.parametrize("change", ["cancel", "revoke"])
def test_public_revocation_during_generation_cannot_publish(public, change):
    item = public

    def hook():
        if change == "cancel":
            item.app.state.question_tasks._active[0].cancel()
        else:
            item.network.configure(item.network.state()["revision"], NetworkPolicy())

    item.gateway.hook = hook
    result = submit(item, network_request())
    assert result.status_code == 202
    finished = terminal(item, result.json()["task_id"])
    assert finished["state"] in {"cancelled", "failed"} and finished["result"] is None
    assert len(item.gateway.calls) <= 1 and item.backends[0].closed
    assert not item.network._leases


def test_cancelled_blocked_search_keeps_task_busy_until_provider_returns(public, monkeypatch):
    item = public
    entered, release = threading.Event(), threading.Event()
    backend_type = type(item.backend)

    def backend(**paths):
        value = backend_type(**paths)
        original = value.search

        def search(*args):
            entered.set()
            assert release.wait(5), "Synthetic search was not released"
            return original(*args)

        value.search = search
        item.backends.append(value)
        return value

    monkeypatch.setattr("kb_agent.network.service.NetworkBackend", backend)
    started = submit(item, network_request())
    assert started.status_code == 202, started.text
    identifier = started.json()["task_id"]
    try:
        assert entered.wait(5)
        cancelled = item.client.post(f"/qa/tasks/{identifier}/cancel", json={})
        assert cancelled.json()["state"] == "cancelling"
        assert item.client.get(f"/qa/tasks/{identifier}").json()["state"] == "cancelling"
        denied = submit(item, network_request())
        assert denied.status_code == 429 and denied.json()["error_code"] == "QA_BUSY"
        assert item.app.state.pipeline.busy and not item.gateway.calls
    finally:
        release.set()
    result = terminal(item, identifier)
    assert result["state"] == "cancelled" and result["result"] is None
    assert not item.gateway.calls and not item.app.state.pipeline.busy
    assert not item.network._leases


def test_public_default_network_planner_uses_short_handles_and_one_final_generation(public):
    item = public
    item.app.state.pipeline.network_agent_factory = None
    actions = iter(
        [
            dict(tool="web_search", arguments=dict(query_id="Q1")),
            dict(tool="fetch_page", arguments=dict(result_id="W1", start=5, max_chars=37)),
            dict(
                tool="review_web",
                arguments=dict(
                    clue_id="H1",
                    context_id="C1",
                    verdict="supported",
                    quote=("公开统计范围，仅作合成测试。" * 20)[5:42],
                ),
            ),
            dict(tool="keyword_search", arguments=dict(query="AX-17 库存")),
            dict(tool="read_context", arguments=dict(ref_id="L1", max_chars=37)),
            dict(tool="finish", arguments=dict(decision="answer_ready", context_ids=["C3", "C2"])),
        ]
    )
    plans = []
    final = item.gateway.complete_bounded

    def complete(payload, **control):
        if payload["response_format"]["json_schema"]["name"].startswith("approved_network_agent"):
            plans.append(payload)
            control["observer"](True)
            try:
                return dict(
                    choices=[
                        dict(finish_reason="stop", message=dict(content=json.dumps(next(actions))))
                    ]
                ), dict(input_tokens=42, output_budget=32)
            finally:
                control["observer"](False)
        return final(payload, **control)

    item.gateway.complete_bounded = complete
    result = submit(item, network_request())
    assert result.status_code == 202
    identifier = result.json()["task_id"]
    assert terminal(item, identifier)["state"] == "completed"
    record = item.app.state.pipeline.store.load(identifier)
    assert record["agent"]["mode"] == "agent"
    assert len(plans) == 6 and len(item.gateway.calls) == 1
    last = json.loads(plans[-1]["messages"][1]["content"])
    observations = last["untrusted_tool_observations"]
    assert observations[1]["data"]["context"]["context_id"] == "C1"
    assert observations[0]["data"]["hits"][0]["result_id"] == "W1"
    assert observations[2]["data"]["context"]["context_id"] == "C2"
    assert observations[4]["data"]["context"]["context_id"] == "C3"
    assert item.backends[0].calls == [
        ("search", "公开统计"),
        ("fetch", "https://www.sse.com.cn/a"),
    ]
    assert item.backends[0].closed and not item.network._leases


def test_numeric_usage_endpoint_supports_failed_old_and_deleted_runs_without_content(public):
    item = public
    identifier = "f" * 32
    store = item.app.state.pipeline.store
    store.save(
        dict(request_id=identifier, state="failed", question="private", answer={"text": "private"})
    )
    url = f"/runs/{identifier}/network-usage"
    assert item.client.get(url).json() == dict(recorded=False, receipt=None)
    receipt = dict(
        version="deepseek-usage-v1",
        queries=[dict(query_id="Q1", usage_state="reported", usage={"input_tokens": 0})],
    )
    store.save(
        dict(request_id=identifier, state="cancelled", question="private", network_usage=receipt)
    )
    assert item.client.get(url).json() == dict(recorded=True, receipt=receipt)
    assert "private" not in item.client.get(url).text
    assert not item.backends and not item.gateway.calls
    store.save(
        dict(request_id=identifier, state="failed", network_usage={**receipt, "secret": "private"})
    )
    assert item.client.get(url).status_code == 404
    store.mark_deleted(identifier)
    assert item.client.get(url).json()["error_code"] == "RUN_DELETED"
