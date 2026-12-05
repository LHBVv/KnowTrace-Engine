"""Synthetic transport, environment credentials and snapshot verification; never uses customer keys."""

import gzip
import json
import os
import socket
import ssl
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from network_scope_helpers import ScopePolicy

from kb_agent.network import http as http_module
from kb_agent.network.control import NetworkControl, WebError
from kb_agent.network.credentials import EnvCredential
from kb_agent.network.files import checked, read_json, strict_json, write
from kb_agent.network.http import (
    MAX_PAGE_BYTES,
    HttpsTransport,
    WebResponse,
    _PinnedConnection,
    checked_url,
    resolve_public,
)
from kb_agent.network.pages import MAX_TEXT_BYTES, PageFetcher, extract
from kb_agent.network.policy import NetworkPolicy, NetworkPolicyError
from kb_agent.network.provider import DeepSeekSearch, SearchHit, SearchResult, create_provider
from kb_agent.network.session import NetworkSession
from kb_agent.network.snapshots import SnapshotStore
from kb_agent.network.usage import UsageLedger

HOSTS = ("www.cninfo.com.cn", "www.sse.com.cn")
URL = "https://www.sse.com.cn/public"


@pytest.fixture(autouse=True)
def no_external_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("No external networking is allowed in this test")

    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)


def error(code, action):
    with pytest.raises((WebError, NetworkPolicyError)) as exc:
        action()
    assert str(exc.value) == code


def dns(addresses=("8.8.8.8",)):
    return [
        (
            socket.AF_INET6 if ":" in ip else socket.AF_INET,
            socket.SOCK_STREAM,
            socket.IPPROTO_TCP,
            "",
            (ip, 443, 0, 0) if ":" in ip else (ip, 443),
        )
        for ip in addresses
    ]


@pytest.mark.parametrize(
    "url",
    [
        "http://www.cninfo.com.cn/",
        "file:///private",
        "https://127.0.0.1/",
        "https://www.cninfo.com.cn:8080/",
        "https://name:pass@www.cninfo.com.cn/",
        "https://www.cninfo.com.cn.evil.example/",
        "https://sub.www.cninfo.com.cn/",
        "https://www.cninfo.com.cn./",
        " https://www.cninfo.com.cn/",
        "https://www.cninfo.com.cn/\n",
        "https://www.cninfo.com.cn/%0dheader",
        "https://www.cninfo.com.cn\\@example.com/",
        "https://www.cninfo.com.cn/中文",
        "https://www.cninfo.com.cn:/",
        "https://www.cninfo.com.cn:0443/",
        "https://[::1]/",
        None,
    ],
)
def test_url_denied_before_network(url):
    error("WEB_URL_DENIED", lambda: checked_url(url, HOSTS))


@pytest.mark.parametrize(
    "ip",
    [
        "127.0.0.1",
        "10.0.0.1",
        "192.168.1.1",
        "169.254.169.254",
        "100.64.0.1",
        "0.0.0.0",
        "224.0.0.1",
        "240.0.0.1",
        "::1",
        "fe80::1",
        "fc00::1",
        "fec0::1",
        "ff02::1",
        "::ffff:8.8.8.8",
        "2002:0808:0808::1",
        "64:ff9b::808:808",
        "::",
    ],
)
def test_mixed_dns_rejects_any_nonpublic_or_transition_address(ip):
    error(
        "WEB_DESTINATION_DENIED",
        lambda: resolve_public("www.cninfo.com.cn", resolver=lambda *a, **k: dns(("8.8.8.8", ip))),
    )


def test_without_windows_stores_only_the_fixed_bundle_is_trusted(monkeypatch, tmp_path):
    # #21: Linux reads one fixed path; the environment still adds nothing.
    certifi = pytest.importorskip("certifi")
    monkeypatch.delattr(ssl, "enum_certificates", raising=False)
    monkeypatch.setenv("SSL_CERT_FILE", certifi.where())
    monkeypatch.setattr(http_module, "SYSTEM_CA_BUNDLE", str(tmp_path / "missing.crt"))
    error("WEB_TLS_UNAVAILABLE", http_module._tls_context)
    monkeypatch.setattr(http_module, "SYSTEM_CA_BUNDLE", certifi.where())
    context = http_module._tls_context()
    assert context.get_ca_certs()
    assert context.keylog_filename is None


def test_a_policy_names_only_a_known_search_source():
    assert type(create_provider("deepseek")).__name__ == "DeepSeekSearch"
    error("WEB_POLICY_INVALID", lambda: create_provider("other"))
    with pytest.raises(NetworkPolicyError):
        NetworkPolicy(provider="other")


def test_pin_numeric_connect_original_host_and_tls_no_keylog(monkeypatch, tmp_path):
    keylog = tmp_path / "tls-secrets.txt"
    monkeypatch.setenv("SSLKEYLOGFILE", str(keylog))
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "unread-ca.pem"))
    monkeypatch.setenv("SSL_CERT_DIR", str(tmp_path / "unread-ca-dir"))

    def forbidden_defaults(*args, **kwargs):
        raise AssertionError("No implicit environment certificate paths")

    monkeypatch.setattr(ssl.SSLContext, "load_default_certs", forbidden_defaults)
    monkeypatch.setattr(ssl.SSLContext, "set_default_verify_paths", forbidden_defaults)
    control = NetworkControl()
    connection = _PinnedConnection(
        checked_url(URL, HOSTS), (socket.AF_INET, ("8.8.8.8", 443)), control
    )
    assert connection._context.check_hostname
    assert connection._context.verify_mode == ssl.CERT_REQUIRED
    assert connection._context.keylog_filename is None
    seen = []

    class Sock:
        def settimeout(self, value):
            pass

        def connect(self, address):
            seen.append(address)

        def getpeername(self):
            return ("8.8.8.8", 443)

        def close(self):
            seen.append("closed")

    raw = Sock()
    monkeypatch.setattr(socket, "socket", lambda *a: raw)

    def wrap(sock, *, server_hostname):
        assert sock is raw
        seen.append(server_hostname)
        return raw

    connection._context = SimpleNamespace(wrap_socket=wrap)
    connection.connect()
    connection.close()
    assert seen == [("8.8.8.8", 443), "www.sse.com.cn", "closed"]
    assert not keylog.exists()


class Wire:
    def __init__(self, chunks, *, headers=(), status=200, failure=None):
        self.chunks, self.headers, self.status = list(chunks), headers, status
        self.calls, self.closed, self.response_closed = [], False, False
        self.failure = failure
        self.sock = SimpleNamespace(settimeout=lambda value: None)

    def set_debuglevel(self, level):
        assert level == 0

    def connect(self):
        self.calls.append("connect")

    def request(self, method, path, *, body, headers):
        self.calls.append((method, path, body, headers))

    def getresponse(self):
        return self

    def getheaders(self):
        return self.headers

    def read1(self, maximum):
        if self.failure:
            raise self.failure
        return self.chunks.pop(0) if self.chunks else b""

    def close(self):
        self.closed = True


def transport(wire, resolver=None):
    return HttpsTransport(
        resolver=resolver or (lambda *a, **k: dns()), connection_factory=lambda *a: wire
    )


def test_http_incremental_limits_and_no_credential_on_page():
    wire = Wire([b"12", b"345"], headers=[("Content-Type", "text/plain")])
    error(
        "WEB_RESPONSE_TOO_LARGE",
        lambda: transport(wire).request(
            "GET", URL, allowed_hosts=HOSTS, control=NetworkControl(), max_bytes=4
        ),
    )
    assert wire.closed
    headers = wire.calls[1][3]
    assert set(headers) == {"User-Agent", "Accept-Encoding", "Connection"}
    assert headers["Accept-Encoding"] == "identity"
    error(
        "WEB_REQUEST_INVALID",
        lambda: transport(Wire([])).request(
            "GET", URL, allowed_hosts=HOSTS, control=NetworkControl(), credential="test-secret"
        ),
    )


@pytest.mark.parametrize(
    "headers,code",
    [
        ([("Content-Length", "4")], "WEB_RESPONSE_INVALID"),
        ([("Content-Length", "-1")], "WEB_RESPONSE_TOO_LARGE"),
        ([("Content-Length", "1"), ("Transfer-Encoding", "chunked")], "WEB_RESPONSE_INVALID"),
        ([("Content-Type", "text/plain"), ("content-type", "text/html")], "WEB_RESPONSE_INVALID"),
    ],
)
def test_bad_http_framing_closes_connection(headers, code):
    wire = Wire([b"x"], headers=headers)
    error(
        code,
        lambda: transport(wire).request("GET", URL, allowed_hosts=HOSTS, control=NetworkControl()),
    )
    assert wire.closed


def test_transport_cancel_after_dns_prevents_connect():
    control = NetworkControl()
    wire = Wire([])

    def resolver(*a, **k):
        control.stop()
        return dns()

    error(
        "WEB_CANCELLED",
        lambda: transport(wire, resolver).request("GET", URL, allowed_hosts=HOSTS, control=control),
    )
    assert not wire.calls


def test_http_failure_is_redacted_no_retry():
    wire = Wire([], failure=OSError("private response details"))
    error(
        "WEB_TRANSPORT_FAILED",
        lambda: transport(wire).request("GET", URL, allowed_hosts=HOSTS, control=NetworkControl()),
    )
    assert len(wire.calls) == 2 and wire.closed


class FakeTransport:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        kwargs["control"].check()
        return self.responses.pop(0)


def response(body, *, status=200, headers=None):
    return WebResponse(status, headers or {"content-type": "text/html; charset=utf-8"}, body)


def test_deepseek_fixed_shape_ignores_remote_summary_and_unstructured_links():
    fake = FakeTransport(
        [
            response(
                json.dumps(
                    {
                        "content": [
                            {
                                "type": "text",
                                "text": "untrusted answer https://www.cninfo.com.cn/prose",
                            },
                            {
                                "type": "web_search_tool_result",
                                "content": [
                                    {"type": "web_search_result", "title": "官方统计", "url": URL},
                                    {
                                        "type": "web_search_result",
                                        "title": "bad",
                                        "url": "http://127.0.0.1/",
                                    },
                                    {
                                        "type": "web_search_result",
                                        "title": "duplicate",
                                        "url": URL + "#anchor",
                                    },
                                ],
                            },
                        ],
                    }
                ).encode()
            )
        ]
    )
    hits = DeepSeekSearch(fake).search("公开统计", HOSTS, "synthetic-secret", NetworkControl())
    assert hits.hits == (SearchHit("官方统计", URL),)
    method, url, params = fake.calls[0]
    assert (method, url) == ("POST", "https://api.deepseek.com/anthropic/v1/messages")
    body = json.loads(params["body"])
    assert body["messages"] == [{"role": "user", "content": [{"type": "text", "text": "公开统计"}]}]
    assert body["tools"][0]["max_uses"] == 5 and body["max_tokens"] == 1024
    assert set(body) == {"model", "max_tokens", "stream", "messages", "tools", "system"}
    assert "最多6个" in body["system"]
    assert b"synthetic-secret" not in params["body"]


@pytest.mark.parametrize(
    "status,code",
    [
        (301, "WEB_SEARCH_FAILED"),
        (401, "WEB_CREDENTIAL_REJECTED"),
        (429, "WEB_SERVICE_LIMIT"),
        (402, "WEB_SERVICE_LIMIT"),
        (500, "WEB_SEARCH_FAILED"),
    ],
)
def test_search_status_no_redirect_or_retry(status, code):
    fake = FakeTransport([response(b"secret body", status=status)])
    error(
        code,
        lambda: DeepSeekSearch(fake).search(
            "公开统计", HOSTS, "synthetic-secret", NetworkControl()
        ),
    )
    assert len(fake.calls) == 1


def test_page_redirect_extraction_and_untrusted_script_removed():
    fake = FakeTransport(
        [
            response(b"", status=302, headers={"location": "/next"}),
            response(
                "<html><head><title>标题</title></head><body><h1>统计说明</h1><script>do_evil()</script><p>公开口径 &amp; 范围。</p></body></html>".encode()
            ),
        ]
    )
    page = PageFetcher(fake).fetch(URL, HOSTS, NetworkControl())
    assert page.original_url == URL and page.final_url.endswith("/next")
    assert page.text == "统计说明\n公开口径 & 范围。"
    assert not page.truncated and page.fetched_at.endswith("+00:00")
    assert all("credential" not in row[2] and "body" not in row[2] for row in fake.calls)


@pytest.mark.parametrize(
    "location", ["http://www.cninfo.com.cn/", "https://127.0.0.1/", "https://unapproved.example/"]
)
def test_redirect_outside_scope_is_not_requested(location):
    fake = FakeTransport([response(b"", status=302, headers={"location": location})])
    error("WEB_URL_DENIED", lambda: PageFetcher(fake).fetch(URL, HOSTS, NetworkControl()))
    assert len(fake.calls) == 1


@pytest.mark.parametrize("location", [" /next", "\t/next", "/ne\nxt", "/next\\", "/next%0a"])
def test_redirect_raw_location_is_checked_before_urljoin(location):
    fake = FakeTransport([response(b"", status=302, headers={"location": location})])
    error("WEB_REDIRECT_DENIED", lambda: PageFetcher(fake).fetch(URL, HOSTS, NetworkControl()))
    assert len(fake.calls) == 1


def test_bounded_gzip_text_prefix_charset_and_no_attachments():
    text, cut, _ = extract(("甲" * 20000 + "DO_NOT_APPEND").encode(), "text/plain", "identity")
    assert cut and len(text.encode()) <= MAX_TEXT_BYTES and "DO_NOT_APPEND" not in text
    error(
        "WEB_RESPONSE_TOO_LARGE",
        lambda: extract(gzip.compress(b"a" * (MAX_PAGE_BYTES + 1)), "text/plain", "gzip"),
    )
    error("WEB_CONTENT_UNSUPPORTED", lambda: extract(b"%PDF", "application/pdf", "identity"))
    error("WEB_PAGE_EMPTY", lambda: extract(b"<script>only_code</script>", "text/html", "identity"))
    text, _, charset = extract(
        '<meta charset="gb18030"><p>公开统计</p>'.encode("gb18030"), "text/html", "identity"
    )
    assert text == "公开统计" and charset == "gb18030"


def page():
    return PageFetcher(FakeTransport([response("<p>公开资料</p>".encode())])).fetch(
        URL, HOSTS, NetworkControl()
    )


def test_snapshot_roundtrip_metadata_tamper_delete_isolation(tmp_path):
    root = tmp_path / "network-snapshots"
    store = SnapshotStore(root)
    a, b = "a" * 32, "b" * 32
    original = page()
    ref = store.save(a, original, HOSTS, NetworkControl())
    second = store.save(b, original, HOSTS, NetworkControl())
    assert SnapshotStore(root).load(ref, HOSTS, NetworkControl()) == original
    path = root / a / (ref.snapshot_id + ".json")
    record = json.loads(path.read_bytes())
    record["page"]["final_url"] = "https://www.cninfo.com.cn/changed"
    path.write_text(json.dumps(record))
    error("WEB_SNAPSHOT_INVALID", lambda: store.load(ref, HOSTS, NetworkControl()))
    store.delete_run(a)
    assert not (root / a).exists()
    assert store.load(second, HOSTS, NetworkControl()) == original
    error("WEB_SNAPSHOT_INVALID", lambda: store.delete_run("../escape"))


def test_snapshot_revalidates_scope_and_rejects_forged_extracted_text(tmp_path):
    store = SnapshotStore(tmp_path / "snapshots")
    original = page()
    error(
        "WEB_SNAPSHOT_INVALID",
        lambda: store.save("a" * 32, replace(original, text="invented"), HOSTS, NetworkControl()),
    )
    ref = store.save("a" * 32, original, HOSTS, NetworkControl())
    error("WEB_URL_DENIED", lambda: store.load(ref, ("www.cninfo.com.cn",), NetworkControl()))


def test_explicit_environment_source_has_no_fallback_or_disk_reads(tmp_path, monkeypatch):
    variable = "KNOWTRACE_TEST_SEARCH_KEY"
    monkeypatch.delenv(variable, raising=False)
    store = EnvCredential(variable)
    assert not store.configured()
    error("WEB_CREDENTIAL_UNAVAILABLE", store.read_for_request)
    monkeypatch.setenv(variable, "synthetic-secret")
    assert store.configured() and store.read_for_request() == "synthetic-secret"
    assert not list(tmp_path.iterdir())
    monkeypatch.delenv(variable)
    assert not store.configured()


def test_environment_presence_does_not_read_value(monkeypatch):
    class PresenceOnly(dict):
        def __getitem__(self, key):
            pytest.fail("configured must not read the key value")

        def get(self, key, default=None):
            pytest.fail("configured must not read the key value")

    monkeypatch.setattr(
        "kb_agent.network.credentials.os.environ",
        PresenceOnly(KNOWTRACE_TEST_SEARCH_KEY="synthetic-secret"),
    )
    assert EnvCredential("KNOWTRACE_TEST_SEARCH_KEY").configured()
    assert not EnvCredential("KNOWTRACE_TEST_MISSING_KEY").configured()


@pytest.mark.parametrize("value", ["", "bad\nvalue", "bad value", "bad!value", "公", "x" * 513])
def test_invalid_environment_value_is_rejected_only_at_request(monkeypatch, value):
    monkeypatch.setenv("KNOWTRACE_TEST_SEARCH_KEY", value)
    source = EnvCredential("KNOWTRACE_TEST_SEARCH_KEY")
    assert source.configured()
    error("WEB_CREDENTIAL_UNAVAILABLE", source.read_for_request)


@pytest.mark.parametrize("name", ["", "invalid-name", "1KEY", "KEY=VALUE", "A" * 129])
def test_environment_variable_name_is_bounded_and_explicit(name):
    error("WEB_CREDENTIAL_INVALID", lambda: EnvCredential(name))


def test_usage_persists_attempts_rollover_and_corruption(tmp_path):
    now = [datetime(2026, 10, 9, tzinfo=UTC)]
    ledger = UsageLedger(tmp_path, now=lambda: now[0], daily=2, monthly=3)
    ledger.reserve()
    UsageLedger(tmp_path, now=lambda: now[0], daily=2, monthly=3).reserve()
    error("WEB_LOCAL_LIMIT", ledger.reserve)
    now[0] += timedelta(days=1)
    ledger.reserve()
    error("WEB_LOCAL_LIMIT", ledger.reserve)
    now[0] = datetime(2026, 11, 1, tzinfo=UTC)
    ledger.reserve()
    (tmp_path / "search-usage.json").write_text("invalid")
    error("WEB_USAGE_UNAVAILABLE", ledger.reserve)


def test_atomic_storage_collision_and_replace_failure_preserve_old_bytes(tmp_path, monkeypatch):
    path = tmp_path / "artifact.json"
    write(path, b"original", immutable=True)
    error("WEB_STORAGE_FAILED", lambda: write(path, b"replacement", immutable=True))

    def fail_replace(*args):
        raise PermissionError("private-path")

    monkeypatch.setattr(os, "replace", fail_replace)
    error("WEB_STORAGE_FAILED", lambda: write(path, b"replacement"))
    assert path.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [path]


def test_storage_rejects_junction_ancestor(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "is_junction", lambda path: path == tmp_path)
    error("WEB_STORAGE_FAILED", lambda: checked(tmp_path / "nested/file"))
    assert not (tmp_path / "nested").exists()


@pytest.mark.parametrize(
    "raw",
    [
        b'{"value":1,"value":2}',
        b'{"nested":{"value":1,"value":2}}',
        b'{"value":NaN}',
        b'{"value":Infinity}',
        b'{"value":-Infinity}',
        b'{"value":1e999}',
    ],
)
def test_strict_json_rejects_ambiguous_and_nonfinite_artifacts(tmp_path, raw):
    with pytest.raises(ValueError):
        strict_json(raw)
    path = tmp_path / "artifact.json"
    path.write_bytes(raw)
    error("WEB_STORAGE_FAILED", lambda: read_json(path, 1024))


def test_json_artifact_read_retains_size_boundary(tmp_path):
    path = tmp_path / "artifact.json"
    raw = '{"value":"公开合成资料"}'.encode()
    path.write_bytes(raw)
    assert read_json(path, len(raw)) == {"value": "公开合成资料"}
    error("WEB_STORAGE_FAILED", lambda: read_json(path, len(raw) - 1))


def test_cooperative_deadline_stops_before_io():
    now = [10.0]
    control = NetworkControl(seconds=2, clock=lambda: now[0])
    assert control.timeout() == 2.0
    now[0] = 12.0
    error("WEB_TIMEOUT", control.check)
    wire = Wire([])
    error(
        "WEB_TIMEOUT",
        lambda: transport(wire).request("GET", URL, allowed_hosts=HOSTS, control=control),
    )
    assert not wire.calls


def make_session(tmp_path, *, provider=None, query_count=1):
    proposals = ScopePolicy(NetworkPolicy(enabled=True))
    scope = proposals.request(["公开统计", "公开政策"][:query_count])
    transport = FakeTransport([response("<p>公开资料</p>".encode()) for _ in range(4)])

    class Backend:
        def search(self, query, allowed, control):
            UsageLedger(tmp_path / "usage").reserve()
            return (
                provider
                or SimpleNamespace(search=lambda *a: SearchResult((SearchHit("统计", URL),), ()))
            ).search(query, allowed, "synthetic-secret", control)

        def fetch(self, url, allowed, run_id, control):
            page = PageFetcher(transport).fetch(url, allowed, control)
            return store.save(run_id, page, allowed, control)

    store = SnapshotStore(tmp_path / "snapshots")
    options = dict(backend=Backend(), snapshots=store)
    session = NetworkSession(scope, proposals, **options)
    return session, proposals, options


def test_direct_search_fetch_snapshot_closed_loop(tmp_path):
    session, proposals, options = make_session(tmp_path)
    hits = session.search("Q1")
    ref = session.fetch(hits[0]["result_id"])
    assert session.read_snapshot(ref).text == "公开资料"
    error("WEB_SEARCH_LIMIT", lambda: session.search("Q1"))
    error("WEB_FETCH_LIMIT", lambda: session.fetch(hits[0]["result_id"]))
    error("WEB_RESULT_HANDLE_INVALID", lambda: session.fetch(URL))
    proposals.configure(NetworkPolicy())
    error("WEB_POLICY_CHANGED", lambda: session.read_snapshot(ref))


def test_invalid_or_expanded_session_scope_is_rejected(tmp_path):
    session, policy, options = make_session(tmp_path)
    error("WEB_SCOPE_INVALID", lambda: NetworkSession({}, policy, **options))
    error(
        "WEB_SCOPE_INVALID",
        lambda: NetworkSession(replace(session._batch, max_searches=3), policy, **options),
    )


def test_unknown_search_failure_spends_attempt_and_never_retries(tmp_path):
    calls = []

    def fail(*args):
        calls.append(1)
        raise RuntimeError("private data")

    session, _, _ = make_session(tmp_path, provider=SimpleNamespace(search=fail))
    error("WEB_SEARCH_FAILED", lambda: session.search("Q1"))
    error("WEB_SEARCH_LIMIT", lambda: session.search("Q1"))
    assert calls == [1]
    assert json.loads((tmp_path / "usage/search-usage.json").read_bytes())["daily"] == 1


def test_cancel_prevents_credentials_usage_and_network(tmp_path):
    session, _, _ = make_session(tmp_path)
    session.cancel()
    error("WEB_CANCELLED", lambda: session.search("Q1"))
    assert not (tmp_path / "usage/search-usage.json").exists()


def test_session_four_fetch_limit_and_policy_change_after_provider(tmp_path):
    provider = SimpleNamespace(
        search=lambda *a: SearchResult(tuple(SearchHit(str(i), URL + str(i)) for i in range(5)), ())
    )
    session, _, _ = make_session(tmp_path, provider=provider)
    hits = session.search("Q1")
    for hit in hits[:4]:
        session.fetch(hit["result_id"])
    error("WEB_FETCH_LIMIT", lambda: session.fetch(hits[4]["result_id"]))
    session, proposals, _ = make_session(tmp_path / "revocation")

    def revoke(*args):
        proposals.configure(NetworkPolicy())
        return SearchResult((SearchHit("统计", URL),), ())

    session._backend.search = revoke
    error("WEB_POLICY_CHANGED", lambda: session.search("Q1"))
    assert not session._results
