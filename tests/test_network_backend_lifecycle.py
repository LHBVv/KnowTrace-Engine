"""Cooperative network lifecycle with synthetic providers and environment values."""

import json
import socket
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.network.backend import NetworkBackend
from kb_agent.network.control import NetworkControl, WebError
from kb_agent.network.pages import PageSnapshot
from kb_agent.network.provider import SearchHit, SearchResult
from kb_agent.network.snapshots import SnapshotStore

KEY_ENV = "KNOWTRACE_TEST_SEARCH_KEY"
HOSTS = ("www.sse.com.cn",)
URL = "https://www.sse.com.cn/public"
RESULT = SearchResult((SearchHit("公开统计", URL),), ("仍须核对的公开线索。",))


def page():
    return PageSnapshot(
        URL,
        URL,
        "2026-10-23T00:00:00+00:00",
        "text/plain; charset=utf-8",
        "identity",
        "utf-8",
        "公开统计",
        "公开统计".encode(),
    )


@pytest.fixture(autouse=True)
def synthetic_network(monkeypatch):
    monkeypatch.setenv(KEY_ENV, "synthetic-secret")

    def forbidden(*args, **kwargs):
        pytest.fail("This fixture must not open a network connection")

    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)


def backend(tmp_path, *, search=None, fetch=None):
    return NetworkBackend(
        credential_env=KEY_ENV,
        usage=tmp_path / "usage",
        snapshots=tmp_path / "snapshots",
        search_provider=SimpleNamespace(search=search or (lambda *args: RESULT)),
        page_fetcher=SimpleNamespace(fetch=fetch or (lambda *args: page())),
    )


def test_search_keeps_original_guard_clock_and_absolute_deadline(tmp_path):
    tick, guards, observations = [10.0], [], []

    def clock():
        return tick[0]

    control = NetworkControl(seconds=40, clock=clock, guard=lambda: guards.append(tick[0]))

    def search(query, allowed, credential, request):
        assert query == "公开统计" and allowed == HOSTS
        assert credential == "synthetic-secret"
        observations.append(request.timeout())
        tick[0] += 6
        observations.append(request.timeout())
        request.check()
        return RESULT

    owner = backend(tmp_path, search=search)
    assert owner.search("公开统计", HOSTS, control) == RESULT
    assert observations == [40.0, 34.0]
    assert len(guards) >= 2 and guards[-1] == 16
    assert not owner.active


@pytest.mark.parametrize(
    "change,code",
    [("cancel", "WEB_CANCELLED"), ("deadline", "WEB_TIMEOUT"), ("policy", "WEB_POLICY_CHANGED")],
)
def test_search_checks_original_control_after_provider_returns(tmp_path, change, code):
    tick, revoked = [10.0], [False]

    def guard():
        if revoked[0]:
            raise WebError("WEB_POLICY_CHANGED")

    control = NetworkControl(seconds=30, clock=lambda: tick[0], guard=guard)

    def search(*args):
        if change == "cancel":
            control.stop()
        elif change == "deadline":
            tick[0] = control.deadline
        else:
            revoked[0] = True
        return RESULT

    owner = backend(tmp_path, search=search)
    with pytest.raises(WebError, match="^" + code + "$"):
        owner.search("公开统计", HOSTS, control)
    assert not owner.active


def test_cancelled_request_does_not_read_key_reserve_usage_or_call_provider(tmp_path, monkeypatch):
    owner = backend(tmp_path)

    def forbidden(*args):
        pytest.fail("Cancelled requests must stop before key, usage or provider access")

    monkeypatch.setattr(owner._credentials, "read_for_request", forbidden)
    monkeypatch.setattr(owner._usage, "reserve", forbidden)
    monkeypatch.setattr(owner._search, "search", forbidden)
    control = NetworkControl()
    control.stop()
    with pytest.raises(WebError, match="WEB_CANCELLED"):
        owner.search("公开统计", HOSTS, control)
    assert not owner.active
    assert not (tmp_path / "usage").exists()


@pytest.mark.parametrize(
    "failure,code",
    [
        (WebError("WEB_SEARCH_INVALID"), "WEB_SEARCH_INVALID"),
        (RuntimeError("synthetic-secret"), "WEB_SEARCH_FAILED"),
    ],
)
def test_failed_search_reserves_one_attempt_without_automatic_retry(tmp_path, failure, code):
    calls = []

    def search(*args):
        calls.append(1)
        raise failure

    owner = backend(tmp_path, search=search)
    for count in (1, 2):
        with pytest.raises(WebError, match="^" + code + "$"):
            owner.search("公开统计", HOSTS, NetworkControl())
        stored = json.loads((tmp_path / "usage/search-usage.json").read_bytes())
        assert stored["daily"] == stored["monthly"] == count
        assert len(calls) == count
        assert not owner.active


def test_fetch_caps_page_timeout_and_saves_verifiable_snapshot_without_reading_key(
    tmp_path, monkeypatch
):
    calls = []

    def fetch(url, allowed, request):
        calls.append((url, allowed, request.timeout()))
        return page()

    owner = backend(tmp_path, fetch=fetch)

    def forbidden(*args):
        pytest.fail("Page fetch must not access search credentials or usage")

    monkeypatch.setattr(owner._credentials, "read_for_request", forbidden)
    monkeypatch.setattr(owner._usage, "reserve", forbidden)
    control = NetworkControl(seconds=40, clock=lambda: 10.0)
    ref = owner.fetch(URL, HOSTS, "a" * 32, control)
    assert calls == [(URL, HOSTS, 5.0)]
    assert SnapshotStore(tmp_path / "snapshots").load(ref, HOSTS, control) == page()
    owner.close()
    assert SnapshotStore(tmp_path / "snapshots").load(ref, HOSTS, control) == page()
    assert not owner.active


@pytest.mark.parametrize(
    "change,code",
    [("cancel", "WEB_CANCELLED"), ("deadline", "WEB_TIMEOUT"), ("close", "WEB_CANCELLED")],
)
def test_blocked_provider_holds_activity_until_return_and_never_publishes_late_success(
    tmp_path, change, code
):
    entered, release, errors = threading.Event(), threading.Event(), []
    closed, tick = [], [10.0]
    control = NetworkControl(seconds=30, clock=lambda: tick[0])

    def search(*args):
        entered.set()
        assert release.wait(5), "Synthetic provider was not released"
        return RESULT

    provider = SimpleNamespace(search=search, close=lambda: closed.append("provider"))
    owner = backend(tmp_path)
    owner._search = provider
    owner._snapshots = SimpleNamespace(close=lambda: closed.append("snapshots"))

    def work():
        try:
            owner.search("公开统计", HOSTS, control)
        except Exception as exc:
            errors.append(str(exc))

    thread = threading.Thread(target=work)
    thread.start()
    try:
        assert entered.wait(5)
        assert owner.active
        with pytest.raises(WebError, match="WEB_BUSY"):
            owner.search("公开统计", HOSTS, NetworkControl())
        if change == "cancel":
            control.stop()
        elif change == "deadline":
            tick[0] = control.deadline
        else:
            owner.close()
            owner.close()
        assert thread.is_alive() and owner.active
        assert errors == [] and closed == []
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive() and not owner.active
    assert errors == [code] and closed == []
    if change == "close":
        with pytest.raises(WebError, match="WEB_CANCELLED"):
            owner.search("公开统计", HOSTS, NetworkControl())


def test_revocation_after_snapshot_save_prevents_publication(tmp_path, monkeypatch):
    owner = backend(tmp_path)
    control = NetworkControl()
    saved, original = [], owner._snapshots.save

    def save(*args):
        ref = original(*args)
        saved.append(ref)
        control.stop()
        return ref

    monkeypatch.setattr(owner._snapshots, "save", save)
    with pytest.raises(WebError, match="WEB_CANCELLED"):
        owner.fetch(URL, HOSTS, "a" * 32, control)
    assert len(saved) == 1 and not owner.active
    assert owner._snapshots.load(saved[0], HOSTS, NetworkControl()) == page()


def test_service_guard_and_activity_reader_do_not_reverse_lock_order(tmp_path):
    service_lock = threading.Lock()
    service_held, guard_entered, read_done = (threading.Event() for _ in range(3))
    errors = []
    owner = backend(tmp_path)

    def guard():
        guard_entered.set()
        assert service_lock.acquire(timeout=2), "Service and backend locks deadlocked"
        service_lock.release()

    def read_activity():
        try:
            with service_lock:
                service_held.set()
                assert guard_entered.wait(2)
                _ = owner.active
                read_done.set()
        except Exception as exc:
            errors.append(type(exc).__name__)

    def search():
        try:
            owner.search("公开统计", HOSTS, NetworkControl(guard=guard))
        except Exception as exc:
            errors.append(type(exc).__name__)

    reader = threading.Thread(target=read_activity)
    requester = threading.Thread(target=search)
    reader.start()
    assert service_held.wait(2)
    requester.start()
    reader.join(4)
    requester.join(4)
    assert not reader.is_alive() and not requester.is_alive()
    assert read_done.is_set() and errors == []
    assert not owner.active
