"""Synthetic settings/API and QA ownership checks; no external requests or existing keys."""

import json
import socket
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from network_scope_helpers import ScopePolicy
from test_qa_api import FakeGateway, FakeWorker, snapshot

from kb_agent.api.app import create_app
from kb_agent.config import LocalSettings
from kb_agent.network.control import NetworkControl, WebError
from kb_agent.network.credentials import EnvCredential
from kb_agent.network.http import checked_url
from kb_agent.network.policy import NetworkPolicy, NetworkPolicyError
from kb_agent.network.service import NetworkService
from kb_agent.network.settings import NetworkSettings
from kb_agent.qa.pipeline import PipelineError
from kb_agent.qa.tasks import QuestionTasks, RequestControl

TEST_KEY_ENV = "KNOWTRACE_TEST_SEARCH_KEY"


@pytest.fixture
def owner(tmp_path, monkeypatch):
    monkeypatch.setenv(TEST_KEY_ENV, "synthetic-secret")
    owner = NetworkService(tmp_path / "network", key_env=TEST_KEY_ENV)

    def forbidden(*args, **kwargs):
        pytest.fail("No network requests or key reads in settings/admission tests")

    monkeypatch.setattr(EnvCredential, "read_for_request", forbidden)
    # Asyncio uses numeric loopback socketpairs on Windows. Forbid DNS/external
    # connects while allowing that local TestClient infrastructure.
    original = socket.socket.connect

    def local_only(sock, address):
        if not isinstance(address, tuple) or address[0] not in {"127.0.0.1", "::1"}:
            forbidden()
        return original(sock, address)

    monkeypatch.setattr(socket.socket, "connect", local_only)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    yield owner
    owner.close()


def enable(owner):
    return owner.configure(owner.state()["revision"], NetworkPolicy(enabled=True))


def test_retired_provider_settings_cannot_silently_enable_new_provider(tmp_path):
    root = tmp_path / "retired-network"
    store = NetworkSettings(root)
    store.save(NetworkPolicy(enabled=True, sensitive_terms=("synthetic-private",)))
    value = json.loads(store.path.read_text(encoding="utf-8"))
    value["policy"]["provider"] = "retired-provider"
    store.path.write_text(json.dumps(value), encoding="utf-8")
    owner = NetworkService(root, key_env="KNOWTRACE_TEST_SEARCH_KEY")
    try:
        state = owner.state()
        assert state["policy"]["provider"] == "deepseek"
        assert state["policy"]["enabled"] is False
        assert state["settings_valid"] is False
        assert json.loads(store.path.read_text(encoding="utf-8")) == value
    finally:
        owner.close()


def test_v1_settings_keep_exact_hosts_until_an_explicit_hierarchy_save(tmp_path):
    root = tmp_path / "legacy-network"
    root.mkdir()
    old = asdict(NetworkPolicy(enabled=True, allowed_domains=("example.com",)))
    del old["include_subdomains"]
    text = json.dumps(dict(version=1, policy=old))
    (root / "settings.json").write_text(text, encoding="utf-8")
    settings = NetworkSettings(root)
    legacy = settings.read()
    assert legacy.enabled and not legacy.include_subdomains
    assert settings.path.read_text(encoding="utf-8") == text
    owner = NetworkService(root, key_env="KNOWTRACE_TEST_SEARCH_KEY")
    try:
        check_error(
            "WEB_DOMAIN_DENIED",
            lambda: ScopePolicy(legacy).request(
                ["公开政策"],
                source_mode="local_first",
                selected_domains=["child.example.com"],
            ),
        )
        owner.configure(
            owner.state()["revision"],
            NetworkPolicy(enabled=True, allowed_domains=("example.com",), include_subdomains=True),
        )
        assert settings.read().include_subdomains
        assert json.loads(settings.path.read_text(encoding="utf-8"))["version"] == 2
    finally:
        owner.close()


def test_domain_presets_are_suggestions_and_do_not_change_the_saved_policy(owner):
    original = owner.state()
    assert original["domain_presets"]
    assert not original["policy"]["enabled"]
    assert not original["policy"]["include_subdomains"]
    original["domain_presets"][0]["domains"].append("forged.example")
    assert "forged.example" not in json.dumps(owner.state())


def test_temporary_request_host_does_not_become_a_historical_or_permanent_scope(owner):
    enable(owner)
    scope = owner.submit(
        ["公开政策"],
        source_mode="local_first",
        selected_domains=["www.cninfo.com.cn"],
        temporary_domains=["extra.example"],
        submit=lambda scope: scope,
    )
    assert scope.temporary_domains == ("extra.example",)
    assert "extra.example" not in owner.state()["policy"]["allowed_domains"]
    reader = owner.historical_reader("a" * 32)
    check_error("WEB_ACCESS_BLOCKED", lambda: reader.check_url("https://extra.example/"))


def test_historical_hierarchy_uses_current_ancestor_denies(owner):
    owner.configure(
        owner.state()["revision"],
        NetworkPolicy(
            enabled=True,
            allowed_domains=("example.com",),
            denied_domains=("private.example.com",),
            include_subdomains=True,
        ),
    )
    reader = owner.historical_reader("a" * 32)
    reader.check_url("https://public.example.com/")
    check_error(
        "WEB_ACCESS_BLOCKED", lambda: reader.check_url("https://child.private.example.com/")
    )


def network_request():
    return dict(
        queries=["公开统计"],
        source_mode="local_first",
        selected_domains=["www.cninfo.com.cn"],
    )


def request_scope(owner):
    return owner.submit(**network_request(), submit=lambda scope: scope)


def check_error(code, call):
    with pytest.raises((WebError, NetworkPolicyError, PipelineError), match="^" + code + "$"):
        call()


def test_defaults_persistence_and_external_credential_presence(owner, tmp_path, monkeypatch):
    monkeypatch.delenv(TEST_KEY_ENV)
    before = owner.state()
    assert before["policy"]["enabled"] is False and not before["credential_configured"]
    assert before["capabilities"] == dict(settings=True, network_qa=False)
    assert not (tmp_path / "network").exists()
    value = enable(owner)
    monkeypatch.setenv(TEST_KEY_ENV, "synthetic-secret")
    assert owner.state()["credential_configured"] and "synthetic" not in json.dumps(owner.state())
    assert owner.state()["revision"] == value["revision"]
    recreated = NetworkService(tmp_path / "network", key_env=TEST_KEY_ENV)
    try:
        assert recreated.state()["policy"]["enabled"]
        assert recreated.state()["credential_configured"]
    finally:
        recreated.close()
    monkeypatch.delenv(TEST_KEY_ENV)
    assert not owner.state()["credential_configured"]
    assert set(p.name for p in (tmp_path / "network").iterdir()) == {"settings.json"}


@pytest.mark.parametrize(
    "raw",
    [b"{", b'{"version":true,"policy":{}}', b'{"version":1,"version":1,"policy":{}}', b"x" * 8193],
)
def test_corrupt_settings_fail_closed_and_explicit_save_repairs(tmp_path, raw):
    root = tmp_path / "network"
    root.mkdir()
    (root / "settings.json").write_bytes(raw)
    owner = NetworkService(root, key_env="KNOWTRACE_TEST_SEARCH_KEY")
    assert not owner.state()["settings_valid"] and not owner.state()["policy"]["enabled"]
    enable(owner)
    assert NetworkSettings(root).read().enabled


def test_policy_mutation_revokes_request_scope_and_qa_after_network_close_before_commit(owner):
    enable(owner)
    control = RequestControl("fixed", seconds=8)
    owner.submit(
        **network_request(),
        submit=lambda b: owner.attach(b, control),
    )
    session = control.network_session
    assert session.run_id == control.identifier
    assert session._control.deadline == control.deadline
    control.close_network()
    assert len(owner._leases) == 1  # Closing network I/O retains a revocable QA decision.
    scope = request_scope(owner)
    revision = owner.state()["revision"]
    owner.configure(revision, NetworkPolicy())
    check_error("WEB_POLICY_CHANGED", lambda: owner.check_current(scope))
    check_error("QA_CANCELLED", control.begin_commit)
    check_error("WEB_CANCELLED", session._control.check)
    control.release_network()
    assert not owner._leases


def test_absolute_deadline_does_not_reset_and_long_qa_still_caps_at_60():
    tick = [100.0]
    control = NetworkControl(clock=lambda: tick[0], deadline=109)
    tick[0] = 106
    assert control.timeout() == 3
    tick[0] = 109
    check_error("WEB_TIMEOUT", control.check)
    assert NetworkControl(clock=lambda: 100, deadline=1000).deadline == 160


def api_client(tmp_path, owner):
    settings = LocalSettings(data_dir=tmp_path)
    app = create_app(
        settings, worker=FakeWorker(), gateway=FakeGateway(), corpus="library", network=owner
    )
    return app, TestClient(app, base_url="http://127.0.0.1:8765")


def test_api_domain_settings_bound_direct_requests_without_saving_temporary_domains(
    owner, tmp_path
):
    _, client = api_client(tmp_path, owner)
    with client:
        state = client.get("/network/state").json()
        assert state["domain_presets"] and not state["policy"]["include_subdomains"]
        policy = dict(
            state["policy"],
            enabled=True,
            allowed_domains=["example.com", "company.example"],
            denied_domains=["private.example.com"],
            include_subdomains=True,
        )
        saved = client.post(
            "/network/settings", json=dict(revision=state["revision"], policy=policy)
        )
        assert saved.status_code == 200, saved.text
        body = dict(
            queries=["公开政策"],
            source_mode="local_first",
            selected_domains=["public.example.com"],
            temporary_domains=["extra.example"],
        )
        scope = owner.submit(**body, submit=lambda scope: scope)
        assert scope.domains == ("public.example.com",)
        assert scope.temporary_domains == ("extra.example",)
        assert scope.include_subdomains is True
        state = client.get("/network/state").json()
        assert state["policy"]["allowed_domains"] == ["company.example", "example.com"]
        assert "extra.example" not in state["policy"]["allowed_domains"]
        check_error(
            "WEB_DOMAIN_DENIED",
            lambda: owner.submit(
                **dict(body, temporary_domains=["child.private.example.com"]),
                submit=lambda _: pytest.fail("Invalid scope admitted"),
            ),
        )


def test_url_scope_keeps_hierarchy_deny_and_temporary_rules():
    scope = dict(
        domains=["example.com"],
        include_subdomains=True,
        denied_domains=["private.example.com"],
        temporary_domains=["extra.example"],
    )
    assert checked_url("https://public.example.com/", scope).host == "public.example.com"
    assert checked_url("https://extra.example/", scope).host == "extra.example"
    for host in (
        "child.private.example.com",
        "example.com.attacker.test",
        "badexample.com",
        "child.extra.example",
    ):
        check_error("WEB_URL_DENIED", lambda host=host: checked_url("https://" + host + "/", scope))
    check_error(
        "WEB_URL_DENIED", lambda: checked_url("https://public.example.com/", ["example.com"])
    )
    check_error(
        "WEB_URL_DENIED",
        lambda: checked_url("https://public.example.com/", dict(scope, include_subdomains="true")),
    )


def test_api_direct_network_request_rejects_unavailable_qa_before_key_access(owner, tmp_path):
    enable(owner)
    app, client = api_client(tmp_path, owner)
    with client:
        for strategy in ("fixed", "agent"):
            r = client.post(
                "/qa/tasks",
                json=dict(question="本机问题", strategy=strategy, network=network_request()),
            )
            assert r.json() == {"error_code": "WEB_QA_UNAVAILABLE"}
            assert r.headers["cache-control"] == "no-store"
        assert not app.state.question_tasks._records
        assert client.post("/network/proposals", json={}).status_code == 404
        assert not app.state.pipeline.busy
        assert client.get("/ready").json()["network"]["network_qa"] is False
    assert not (tmp_path / "network/usage").exists()
    assert not (tmp_path / "network/staging").exists()


@pytest.mark.parametrize(
    "headers,content,status",
    [
        ({"origin": "https://outside.example", "content-type": "application/json"}, "{}", 403),
        ({"origin": "null", "content-type": "application/json"}, "{}", 403),
        ({"content-type": "application/x-www-form-urlencoded"}, "value=synthetic-secret", 415),
        ({"content-type": "application/json"}, '{"unexpected":"synthetic-secret"}', 422),
        ({"content-type": "application/json"}, '"' + "公" * 2800 + '"', 413),
    ],
)
def test_api_bounds_anonymous_errors_no_mutation(owner, tmp_path, headers, content, status):
    _, client = api_client(tmp_path, owner)
    before = owner.state()
    result = client.post("/network/settings", content=content.encode("utf-8"), headers=headers)
    assert result.status_code == status
    assert "synthetic" not in result.text and "公" not in result.text
    assert owner.state() == before


def test_removed_secret_mutation_routes_never_accept_or_expose_key(owner, tmp_path):
    _, client = api_client(tmp_path, owner)
    before = owner.state()
    for route in ("/network/credential", "/network/credential/clear"):
        result = client.post(
            route, json=dict(revision=before["revision"], value="synthetic-secret")
        )
        assert result.status_code == 404
        assert "synthetic" not in result.text
    assert owner.state() == before
    assert client.get("/network/state").json()["credential_configured"]
    assert client.get("/network").status_code == 200
    assert "default-src 'none'" in client.get("/network").headers["content-security-policy"]


def test_no_explicit_owner_disables_network_settings_and_qa(tmp_path):
    _, client = api_client(tmp_path, None)
    assert client.get("/ready").json()["network"] == dict(settings=False, network_qa=False)
    assert client.get("/network/state").json() == {"error_code": "WEB_SETTINGS_UNAVAILABLE"}
    assert not (tmp_path / "network").exists()


def test_internal_task_busy_and_thread_start_failure_release_admission(owner, monkeypatch):
    enable(owner)
    pipeline = SimpleNamespace(
        network_supported=True,
        network=owner,
        _busy=threading.Lock(),
        validate_strategy=lambda _: None,
        recovery_required=False,
    )
    tasks = QuestionTasks(pipeline, network=owner)
    pipeline._busy.acquire()
    check_error("QA_BUSY", lambda: tasks.submit("自编题", "agent", network=network_request()))
    assert not owner._leases and not tasks._records
    pipeline._busy.release()
    monkeypatch.setattr(threading.Thread, "start", lambda _: (_ for _ in ()).throw(RuntimeError()))
    check_error("QA_FAILED", lambda: tasks.submit("自编题", "agent", network=network_request()))
    assert not pipeline._busy.locked() and not owner._leases and not tasks._records
    assert request_scope(owner).queries == ("公开统计",)


@pytest.mark.parametrize(
    "outcome", ["success", "generation_error", "cleanup_error", "cancel", "timeout"]
)
def test_real_pipeline_closes_network_before_save_and_keeps_gate_on_cleanup_failure(
    tmp_path, monkeypatch, outcome
):
    settings = LocalSettings(data_dir=tmp_path, retrieval_profile="legacy-small")
    worker, gateway = FakeWorker(), FakeGateway()
    worker.ready = True
    pipeline = create_app(settings, worker=worker, gateway=gateway).state.pipeline
    control = RequestControl("fixed")
    events = []

    class Lease:
        def close(self):
            assert pipeline.busy
            assert pipeline.store.load(control.identifier)["state"] != "completed"
            events.append("closed")
            if outcome == "cleanup_error":
                raise WebError("WEB_CLEANUP_FAILED")

        def release(self):
            events.append("released")

    control.attach_network(Lease())
    monkeypatch.setattr(pipeline, "_retrieve", lambda *a: snapshot())

    def bounded(*args, **kwargs):
        if outcome == "generation_error":
            raise ValueError("never exposed")
        if outcome == "cancel":
            control.cancel()
        if outcome == "timeout":
            control.deadline = time.monotonic() - 1
        return gateway.complete_with_metadata(*args)

    monkeypatch.setattr(gateway, "complete_bounded", bounded, raising=False)
    if outcome == "success":
        assert pipeline.answer("自编问题", control=control)["status"] == "supported"
    else:
        expected = {
            "generation_error": "QA_FAILED",
            "cleanup_error": "QA_CLEANUP_FAILED",
            "cancel": "QA_CANCELLED",
            "timeout": "QA_TIMEOUT",
        }[outcome]
        check_error(expected, lambda: pipeline.answer("自编问题", control=control))
    assert "closed" in events and events[-1] == "released"
    assert pipeline.busy == (outcome == "cleanup_error")
    assert pipeline.store.load(control.identifier)["state"] == (
        "completed" if outcome == "success" else "cancelled" if outcome == "cancel" else "failed"
    )


def test_shutdown_attempts_remaining_owners_after_one_failure(owner, tmp_path, monkeypatch):
    app, client = api_client(tmp_path, owner)
    events = []

    def fail():
        events.append("worker")
        raise ValueError("private shutdown error")

    monkeypatch.setattr(app.state.pipeline.worker, "close", fail)
    monkeypatch.setattr(owner, "close", lambda: events.append("network"))
    monkeypatch.setattr(app.state.question_tasks, "close", lambda: events.append("tasks"))
    with pytest.raises(PipelineError, match="QA_CLEANUP_FAILED"):
        with client:
            pass
    # Stop and settle callers before releasing their shared retrieval resources.
    assert events == ["network", "tasks", "worker"]


def test_shutdown_keeps_library_lease_if_task_has_not_settled(tmp_path, monkeypatch):
    events = []
    library = SimpleNamespace(
        bind=lambda *a: None,
        initialize=lambda: None,
        _initialized=True,
        close=lambda **kw: events.append(kw),
    )
    app = create_app(
        LocalSettings(data_dir=tmp_path),
        worker=FakeWorker(),
        gateway=FakeGateway(),
        library=library,
    )
    monkeypatch.setattr(
        app.state.question_tasks,
        "close",
        lambda: (_ for _ in ()).throw(PipelineError("QA_CLEANUP_FAILED")),
    )
    with pytest.raises(PipelineError, match="QA_CLEANUP_FAILED"):
        with TestClient(app, base_url="http://127.0.0.1:8765"):
            pass
    assert events == [dict(retain_lease=True, close_retrieval=False)]


def test_diagnostics_exclude_operational_and_orphan_network_files(owner, tmp_path):
    from kb_agent.observability.support import diagnostics
    from kb_agent.storage.catalog import Catalog

    enable(owner)
    for directory in ("usage", "snapshots", "staging"):
        path = tmp_path / "network" / directory / "private-sentinel"
        path.parent.mkdir()
        path.write_bytes(b"synthetic-network-private")
    with Catalog(tmp_path, initialize=True) as catalog:
        report = diagnostics(catalog, LocalSettings(data_dir=tmp_path), probe=lambda _: {})
        assert "synthetic-network-private" not in json.dumps(report)
        assert "credential" not in json.dumps(report)
