"""Opt in with KNOWTRACE_TEST_JAEGER=1; use an already running loopback Jaeger.

Optional KNOWTRACE_JAEGER_{COLLECTOR,QUERY,WAIT_SECONDS,EVIDENCE_DIR} override
http://127.0.0.1:4317, http://127.0.0.1:16686, 30 seconds and no saved artifacts.
The real gRPC fixture uses self-authored records and ReportingGateway, never a real model.
"""

import hashlib
import http.client
import ipaddress
import json
import os
import time
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

import pytest
from test_grpc_answer import PB, TOKEN, WS, ReportingGateway, answer_request, auth, read_request
from test_grpc_answer import make_engine as make_engine_fixture
from test_library_qa import library as library_fixture

from kb_agent.grpc_service.answer import run_key
from kb_agent.observability import tracing

library, make_engine = library_fixture, make_engine_fixture
STEPS = ("qa.retrieval", "qa.payload", "qa.generation", "qa.citation")
NAMES = {"qa.answer", "llm.generation", *STEPS}
STANDARD_TAGS = {"otel.scope.name", "span.kind"}  # Observed in the local Jaeger OTLP reply.


def loopback_origin(value):
    url = urlsplit(value)
    assert url.scheme in {"http", "https"}, "JAEGER_SCHEME_INVALID"
    assert not (url.username or url.password or url.query or url.fragment), "JAEGER_ORIGIN_INVALID"
    assert url.path in {"", "/"} and url.hostname, "JAEGER_ORIGIN_INVALID"
    host = "127.0.0.1" if url.hostname.lower() == "localhost" else url.hostname
    assert "%" not in host and ipaddress.ip_address(host).is_loopback, "JAEGER_NOT_LOOPBACK"
    assert url.port is not None and 0 < url.port < 65536, "JAEGER_PORT_REQUIRED"
    host = f"[{host}]" if ":" in host else host
    return f"{url.scheme}://{host}:{url.port}"


def query_trace(origin, trace_id):
    url = urlsplit(origin)
    client = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    connection = client(url.hostname, url.port, timeout=3)  # No proxy or redirect handling.
    try:
        connection.request("GET", "/api/traces/" + trace_id)
        response = connection.getresponse()
        raw = response.read(4 * 1024 * 1024 + 1)
        assert len(raw) <= 4 * 1024 * 1024, "JAEGER_REPLY_TOO_LARGE"
        assert response.status in {200, 404}, "JAEGER_HTTP_FAILED_OR_REDIRECTED"
        return response.status, json.loads(raw), raw
    finally:
        connection.close()


def check_trace(payload, trace_id, parent_id, identifier, forbidden):
    assert len(payload.get("data") or []) == 1, "JAEGER_TRACE_MISSING"
    trace = payload["data"][0]
    spans = {span["operationName"]: span for span in trace["spans"]}
    assert set(spans) == NAMES and len(trace["spans"]) == 6, "JAEGER_SIX_SPANS_REQUIRED"
    assert len({span["spanID"] for span in spans.values()}) == 6, "JAEGER_SPAN_IDS_NOT_UNIQUE"
    assert trace["traceID"] == trace_id, "JAEGER_TRACE_MISMATCH"
    parents = {}
    for name, span in spans.items():
        assert span["traceID"] == trace_id, "JAEGER_SPAN_TRACE_MISMATCH"
        assert trace["processes"][span["processID"]]["serviceName"] == tracing.SERVICE
        (reference,) = span["references"]
        assert reference["refType"] == "CHILD_OF" and reference["traceID"] == trace_id
        parents[name] = reference["spanID"]
        values = {tag["key"]: tag["value"] for tag in span.get("tags", [])}
        assert set(values) <= tracing.ATTRIBUTES | STANDARD_TAGS, "JAEGER_UNEXPECTED_CONTENT_TAG"
        assert not span.get("logs") and values.get("error") is not True
        if name.startswith("qa."):
            assert values["run_id"] == identifier, "JAEGER_REQUEST_UNBOUND"
    assert parents["qa.answer"] == parent_id, "JAEGER_W3C_PARENT_MISMATCH"
    assert all(parents[name] == spans["qa.answer"]["spanID"] for name in STEPS)
    assert parents["llm.generation"] == spans["qa.generation"]["spanID"]
    decoded = json.dumps(payload, ensure_ascii=False)
    assert all(text not in decoded for text in forbidden if text), "JAEGER_CONTENT_LEAK"
    return {
        "span_count": 6,
        "service_name": tracing.SERVICE,
        "run_key": identifier,
        "span_ids": {name: span["spanID"] for name, span in spans.items()},
    }


@pytest.mark.skipif(
    os.environ.get("KNOWTRACE_TEST_JAEGER") != "1", reason="requires opt-in and loopback Jaeger"
)
def test_real_jaeger_contains_the_grpc_answer_w3c_trace(make_engine, monkeypatch):
    collector = loopback_origin(os.getenv("KNOWTRACE_JAEGER_COLLECTOR", "http://127.0.0.1:4317"))
    query = loopback_origin(os.getenv("KNOWTRACE_JAEGER_QUERY", "http://127.0.0.1:16686"))
    wait = float(os.getenv("KNOWTRACE_JAEGER_WAIT_SECONDS", "30"))
    assert 0 < wait <= 120 and tracing._provider is None
    # Do not inherit production OTLP headers, resource text, sampling or proxy configuration.
    for name in list(os.environ):
        if name.startswith("OTEL_") or name.lower() in {
            "grpc_proxy",
            "http_proxy",
            "https_proxy",
            "all_proxy",
        }:
            monkeypatch.delenv(name)
    nonce, parent_id = uuid4().hex, "f0e1d2c3b4a59687"
    traceparent = f"00-{nonce}-{parent_id}-01"
    request_id, question = "jaeger-check-" + nonce, "库存编号? question-canary-" + nonce
    ignored = "ignored-metadata-canary-" + nonce
    summary = {"status": "failed", "traceparent": traceparent, "request_id": request_id}
    evidence, success_raw = None, None
    if directory := os.getenv("KNOWTRACE_JAEGER_EVIDENCE_DIR"):
        evidence = Path(directory) / nonce
        assert evidence.is_absolute(), "JAEGER_EVIDENCE_PATH_MUST_BE_ABSOLUTE"
        evidence.mkdir(parents=True)  # A fresh directory; never overwrite earlier evidence.
    try:
        status, before, _ = query_trace(query, nonce)
        summary["first_absence_http"] = status
        assert not before.get("data"), "JAEGER_TRACE_ALREADY_EXISTS"
        engine = make_engine(ReportingGateway(), tracing="otlp", tracing_endpoint=collector)
        provider = tracing.configure(engine.settings)
        request = answer_request(
            request_id=request_id, question=question, strategy=PB.STRATEGY_FAST
        )
        metadata = [*auth(), ("traceparent", traceparent), ("baggage", "canary=" + ignored)]
        stream = list(engine.stub.Answer(request, metadata=metadata, timeout=30))
        assert sum(event.HasField("done") for event in stream) == 1 and stream[-1].HasField("done")
        done = stream[-1].done
        assert done.request_id == request_id and done.result.status == PB.ANSWER_STATUS_SUPPORTED
        assert len(engine.gateway.calls) == 1  # The only model call is the local fake.
        record = engine.stub.GetRun(read_request(request_id), metadata=auth(), timeout=10).run
        assert record.request_id == record.request.request_id == request_id
        assert record.request.question == question and record.state == PB.RUN_STATE_SUCCEEDED
        identifier = run_key(WS, request_id)
        assert engine.store.load(identifier)["engine_request"]["request_id"] == request_id
        assert provider.force_flush(timeout_millis=10000), "JAEGER_EXPORT_FLUSH_TIMED_OUT"
        forbidden = [
            question,
            request_id,
            ignored,
            TOKEN,
            "AX-17",
            *[c.text for c in done.result.claims],
            *[row["text"] for row in engine.repository.records()],
        ]
        deadline = time.monotonic() + wait
        while True:
            status, payload, raw = query_trace(query, nonce)
            visible = {s["operationName"] for t in payload.get("data") or [] for s in t["spans"]}
            if status == 200 and NAMES <= visible:
                break
            assert time.monotonic() < deadline, "JAEGER_TRACE_TIMEOUT"
            time.sleep(0.2)
        summary.update(
            check_trace(payload, nonce, parent_id, identifier, forbidden),
            status="passed",
            success_http=status,
            collector=collector,
            query=query,
        )
        success_raw = raw
        summary["response_sha256"] = hashlib.sha256(raw).hexdigest()
    finally:
        tracing.shutdown()
        if evidence:
            if success_raw is not None:
                (evidence / "jaeger-success.json").write_bytes(success_raw)
            (evidence / "summary.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )


def test_non_loopback_jaeger_is_rejected():
    with pytest.raises(AssertionError, match="JAEGER_NOT_LOOPBACK"):
        loopback_origin("http://192.168.1.1:4317")


def test_missing_jaeger_spans_cannot_pass():
    with pytest.raises(AssertionError, match="JAEGER_SIX_SPANS_REQUIRED"):
        check_trace({"data": [{"spans": []}]}, "1" * 32, "2" * 16, "3" * 32, [])
