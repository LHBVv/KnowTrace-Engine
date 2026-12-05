"""Synthetic wire tests for production search requests, parsing and diagnostics."""

import json
import socket
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from test_network_backend import Wire, dns

from kb_agent.network import deepseek
from kb_agent.network.control import NetworkControl, WebError
from kb_agent.network.http import HttpsTransport, WebResponse

HOSTS = ("www.cninfo.com.cn", "www.sse.com.cn")
QUERY = "公开统计"
URL = "https://www.sse.com.cn/public"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def denied(*a, **k):
        pytest.fail("No real DNS or HTTP in search unit tests")

    monkeypatch.setattr(socket, "getaddrinfo", denied)
    monkeypatch.setattr(socket, "create_connection", denied)
    original_connect = socket.socket.connect

    def local_connect(sock, address):
        if isinstance(address, tuple) and address[0] in {"127.0.0.1", "::1"}:
            return original_connect(sock, address)  # asyncio self-pipe on Windows.
        return denied()

    monkeypatch.setattr(socket.socket, "connect", local_connect)


def response(value, status=200):
    return WebResponse(status, {}, json.dumps(value).encode())


def payload(url=URL):
    return {
        "model": "deepseek-flash",
        "stop_reason": "end_turn",
        "content": [
            {
                "type": "text",
                "text": "Unverified summary",
                "citations": [{"url": "https://evil.invalid/"}],
            },
            {
                "type": "web_search_tool_result",
                "content": [
                    {"type": "web_search_result", "title": "<script>untrusted</script>", "url": url}
                ],
            },
        ],
    }


def test_fixed_search_request():
    body = deepseek.request_body(QUERY)
    assert set(body) == {"model", "max_tokens", "stream", "messages", "tools", "system"}
    assert body["system"] == deepseek.SEARCH_INSTRUCTIONS
    assert body["messages"] == [{"role": "user", "content": [{"type": "text", "text": QUERY}]}]
    assert body["tools"][0]["max_uses"] == 5 and body["max_tokens"] == 1024


@pytest.mark.parametrize(
    "query", ["sk-syntheticsecret", "E:/private/file", "api_key=syntheticsecret", "公开\n统计"]
)
def test_query_safeguards(query):
    with pytest.raises(ValueError):
        deepseek.request_body(query)


def test_search_timeout_adapts_original_deadline_cancellation_and_policy_guard():
    tick = [10.0]
    control = NetworkControl(seconds=20, clock=lambda: tick[0])
    search = deepseek.SearchControl(control)
    assert search.clock is control.clock
    assert control.timeout() == 5 and search.timeout() == 20
    control.deadline = 16
    assert search.deadline == 16
    tick[0] = 15
    assert search.timeout() == 1

    def revoked():
        raise WebError("WEB_POLICY_CHANGED")

    control.guard = revoked
    with pytest.raises(WebError, match="WEB_POLICY_CHANGED"):
        search.check()
    control.guard = lambda: None
    tick[0] = 16
    with pytest.raises(WebError, match="WEB_TIMEOUT"):
        search.timeout()
    tick[0] = 15
    control.stop()
    with pytest.raises(WebError, match="WEB_CANCELLED"):
        search.check()


@pytest.mark.parametrize(
    "raw",
    [
        b'{"content":[],"content":[]}',
        b'{"usage":{"input_tokens":1,"input_tokens":2}}',
        b'{"usage":{"input_tokens":NaN}}',
        b'{"usage":{"input_tokens":Infinity}}',
        b'{"usage":{"input_tokens":-Infinity}}',
        b'{"usage":{"input_tokens":1e999}}',
    ],
)
def test_ambiguous_or_nonfinite_search_json_fails_before_content(raw):
    with pytest.raises(deepseek.SearchResponseError, match="WEB_SEARCH_INVALID") as exc:
        deepseek.parse_search(WebResponse(200, {}, raw), HOSTS)
    assert exc.value.diagnostics["failure_stage"] == "json"


def test_transport_pins_endpoint_and_never_attaches_auth_to_get():
    wire = Wire([b"{}"])
    transport = deepseek.DeepSeekTransport(
        resolver=lambda *a, **k: dns(), connection_factory=lambda *a: wire
    )
    transport.request(
        "POST",
        deepseek.ENDPOINT,
        allowed_hosts=("api.deepseek.com",),
        control=NetworkControl(),
        body=b"{}",
        credential="synthetic-secret",
    )
    headers = wire.calls[1][3]
    assert headers["x-api-key"] == "synthetic-secret"
    assert headers["anthropic-version"] == "2023-06-01"
    assert wire.closed
    for selected, url, host in [
        (transport, "https://other.example/search", "other.example"),
        (HttpsTransport(), deepseek.ENDPOINT, "api.deepseek.com"),
    ]:
        with pytest.raises(WebError, match="WEB_REQUEST_INVALID"):
            selected.request(
                "POST",
                url,
                allowed_hosts=(host,),
                control=NetworkControl(),
                body=b"{}",
                credential="synthetic-secret",
            )
    with pytest.raises(WebError, match="WEB_REQUEST_INVALID"):
        transport.request(
            "GET",
            URL,
            allowed_hosts=HOSTS,
            control=NetworkControl(),
            credential="synthetic-secret",
        )


@pytest.mark.parametrize(
    "status,code",
    [
        (401, "WEB_CREDENTIAL_REJECTED"),
        (402, "WEB_SERVICE_LIMIT"),
        (429, "WEB_SERVICE_LIMIT"),
        (302, "WEB_SEARCH_FAILED"),
        (500, "WEB_SEARCH_FAILED"),
    ],
)
def test_remote_errors_never_expose_text(status, code):
    with pytest.raises(WebError) as exc:
        deepseek.parse_search(response({"error": {"message": "synthetic-secret"}}, status), HOSTS)
    assert str(exc.value) == code


@pytest.mark.parametrize(
    "content",
    [
        [],
        [{"type": "text", "text": "https://www.sse.com.cn/public"}],
        [{"type": "web_search_tool_result", "content": []}],
    ],
)
def test_200_or_prose_is_not_search_success(content):
    with pytest.raises(WebError, match="WEB_SEARCH_NO_SOURCES"):
        deepseek.parse_search(response({"content": content}), HOSTS)


@pytest.mark.parametrize(
    "change",
    [
        lambda p: p.update(content={}),
        lambda p: p.update(usage={"output_tokens": True}),
        lambda p: p.update(usage={"server_tool_use": {"web_search_requests": 6}}),
        lambda p: p["content"].extend([p["content"][-1]] * 5),
        lambda p: p["content"][-1].update(content={"type": "unexpected"}),
    ],
)
def test_bad_contract_rejected(change):
    value = payload()
    change(value)
    with pytest.raises(WebError, match="WEB_SEARCH_INVALID"):
        deepseek.parse_search(response(value), HOSTS)


def test_only_structured_allowed_urls_and_usage_unknown():
    value = deepseek.parse_search(response(payload()), HOSTS)
    assert [row["url"] for row in value["sources"]] == [URL]
    assert value["usage"] is None and value["unverified_summary_present"]
    assert "Unverified summary" not in json.dumps(value)
    denied = deepseek.parse_search(response(payload("https://other.gov.cn/public")), HOSTS)
    assert denied["sources"] == [] and denied["source_count"] == 1


@pytest.mark.parametrize("uses", [1, 2, 5])
def test_multiple_searches_within_five_uses_remain_bounded(uses):
    value = payload()
    block = value["content"][-1]
    block["content"] = [dict(block["content"][0], url=f"{URL}/{i}") for i in range(50)]
    value["content"] = [block] * uses
    value["usage"] = {"server_tool_use": {"web_search_requests": uses}}
    parsed = deepseek.parse_search(response(value), HOSTS)
    assert parsed["source_count"] == 50 * uses
    assert len(parsed["sources"]) == 5


@pytest.mark.parametrize("tool_code", ["max_uses_exceeded", "unavailable", "synthetic-secret"])
def test_native_tool_error_preserves_only_allowlisted_diagnostics(tool_code):
    value = payload()
    value["usage"] = {"input_tokens": 17, "output_tokens": 4, "private": "synthetic-secret"}
    value["content"][-1]["content"] = {
        "type": "web_search_tool_result_error",
        "error_code": tool_code,
        "message": "synthetic-secret",
    }
    with pytest.raises(deepseek.SearchResponseError) as exc:
        deepseek.parse_search(response(value), HOSTS)
    assert exc.value.code == "WEB_SEARCH_TOOL_FAILED"
    detail = exc.value.diagnostics
    assert detail["http_status"] == 200 and detail["failure_stage"] == "tool_error"
    assert detail["tool_error_code"] == (
        "unknown" if tool_code == "synthetic-secret" else tool_code
    )
    assert detail["usage_state"] == "reported"
    assert detail["usage"] == {"input_tokens": 17, "output_tokens": 4}
    assert "synthetic-secret" not in json.dumps(detail)
    assert "Unverified summary" not in json.dumps(detail)


@pytest.mark.parametrize(
    "wire,stage,usage_state",
    [
        (WebResponse(200, {}, b"not JSON synthetic-secret"), "json", "unknown"),
        (response({"content": {"private": "synthetic-secret"}}), "content", "unknown"),
        (response(payload() | {"usage": {"output_tokens": True}}), "usage", "invalid"),
        (response(payload() | {"model": "synthetic secret"}), "model", "unknown"),
        (response({"content": [], "usage": {"input_tokens": 8}}), "no_sources", "reported"),
        (response({"error": {"message": "synthetic-secret"}}, 429), "http_status", "unknown"),
    ],
)
def test_failure_stage_survives_without_response_text(wire, stage, usage_state):
    with pytest.raises(deepseek.SearchResponseError) as exc:
        deepseek.parse_search(wire, HOSTS)
    detail = exc.value.diagnostics
    assert detail["failure_stage"] == stage and detail["usage_state"] == usage_state
    assert detail["http_status"] == wire.status and detail["response_bytes"] == len(wire.body)
    assert "synthetic" not in json.dumps(detail)


def test_reported_excess_usage_remains_visible_but_cannot_pass_search():
    value = payload() | {"usage": {"server_tool_use": {"web_search_requests": 6}}}
    with pytest.raises(deepseek.SearchResponseError, match="WEB_SEARCH_INVALID") as exc:
        deepseek.parse_search(response(value), HOSTS)
    assert exc.value.diagnostics["failure_stage"] == "usage"
    assert exc.value.diagnostics["usage"] == value["usage"]


@pytest.mark.parametrize(
    "mutation",
    [
        {"message": "synthetic-secret"},
        {"failure_stage": "synthetic-secret"},
        {"tool_error_code": "synthetic-secret"},
        {"http_status": True},
        {"response_bytes": -1},
        {"usage_state": "reported"},
        {"usage": {"private": "synthetic-secret"}},
    ],
)
def test_forged_diagnostics_fail_closed(mutation):
    with pytest.raises(deepseek.SearchResponseError) as exc:
        deepseek.parse_search(WebResponse(200, {}, b"bad JSON"), HOSTS)
    with pytest.raises(WebError, match="WEB_WORKER_FAILED"):
        deepseek.validate_diagnostics(exc.value.diagnostics | mutation)
