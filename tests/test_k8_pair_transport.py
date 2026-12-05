"""Self-authored wire fixtures: no corpus, real model or external service."""

import io
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import grpc
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import k8_pair_transport as transport

pb = transport.pb


def events(request_id):
    citation = pb.Citation(evidence_id="E1.S1", quote="自编原文")
    return [
        pb.AnswerResponse(citation=citation),
        pb.AnswerResponse(claim_checked=pb.ClaimChecked(text="自编结论", evidence_ids=["E1.S1"])),
        pb.AnswerResponse(
            done=pb.Done(
                request_id=request_id,
                finish_reason=pb.FINISH_REASON_STOP,
                result=pb.AnswerResult(
                    status=pb.ANSWER_STATUS_SUPPORTED,
                    actual_strategy=pb.STRATEGY_FAST,
                    claims=[pb.Claim(text="自编结论", evidence_ids=["E1.S1"])],
                    missing_info=["自编缺项"],
                    citations=[citation],
                ),
            )
        ),
    ]


def test_direct_reuses_tls_channel_preserves_history_and_waits_for_clean_eof(monkeypatch):
    channels, calls = [], []
    clock = [0]
    monkeypatch.setattr(transport.time, "monotonic_ns", lambda: clock[0])

    def channel(target, credentials, options):
        channels.append((target, credentials, options))
        return SimpleNamespace(close=lambda: None)

    def answer(request, **kwargs):
        calls.append((request, kwargs))
        yield from events(request.request_id)
        clock[0] += 1000  # Done alone is not the end of the measurement.

    monkeypatch.setattr(transport.grpc, "secure_channel", channel)
    monkeypatch.setattr(
        transport, "EngineServiceStub", lambda channel: SimpleNamespace(Answer=answer)
    )
    client = transport.Direct("localhost:50051", b"self-authored CA", "test-token", "ws", "kb")
    history = [pb.Turn(role=pb.ROLE_ASSISTANT, content="本侧之前回答", request_id="earlier")]
    first = client.answer("自编问题", history)
    second = client.answer("本侧追问")
    assert first["ok"] and second["ok"] and first["request_id"] != second["request_id"]
    assert first["answer_elapsed_ns"] == second["answer_elapsed_ns"] == 1000
    assert first["assistant_text"] == "自编结论\n自编缺项"
    assert len(channels) == 1 and ("grpc.enable_retries", 0) in channels[0][2]
    assert calls[0][0].history == history
    assert calls[0][0].strategy == pb.STRATEGY_FAST and not calls[0][0].support_check
    assert calls[0][1]["timeout"] == 120
    assert calls[0][1]["metadata"] == [("x-trace-id", first["trace_id"])]


@pytest.mark.parametrize("mode", ["missing", "duplicate", "error_after_done"])
def test_direct_rejects_bad_ending_without_retry_or_remote_text(monkeypatch, mode):
    count = []

    class RemoteError(grpc.RpcError):
        def code(self):
            return grpc.StatusCode.UNAVAILABLE

    def answer(request, **kwargs):
        count.append(request.request_id)
        sequence = events(request.request_id)
        yield from sequence[:-1] if mode == "missing" else sequence
        if mode == "duplicate":
            yield sequence[-1]
        if mode == "error_after_done":
            raise RemoteError("remote private error")

    monkeypatch.setattr(
        transport.grpc, "secure_channel", lambda *a, **kw: SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setattr(
        transport, "EngineServiceStub", lambda channel: SimpleNamespace(Answer=answer)
    )
    client = transport.Direct("localhost:1", b"CA", "test-token", "ws", "kb")
    receipt = client.answer("private question")
    assert not receipt["ok"] and len(count) == 1
    assert receipt["request_id"] == count[0]
    assert "private" not in json.dumps(receipt)


def test_history_matches_go_window_uses_utf8_bytes_and_never_strips_or_skips():
    pairs = [(f" q{n} ", f" a{n}\n", f"id-{n}") for n in range(12)]
    history = transport.next_history(pairs)
    assert len(history) == 20
    assert history[0].content == " q2 " and history[-1].content == " a11\n"
    assert all(not turn.HasField("request_id") for turn in history[::2])
    assert [turn.request_id for turn in history[1::2]] == [f"id-{n}" for n in range(2, 12)]
    assert [turn.role for turn in history[:2]] == [pb.ROLE_USER, pb.ROLE_ASSISTANT]
    newest = ("中", "😀", "new")  # Seven UTF-8 bytes, not two code points.
    assert len(transport.next_history([("a" * 65528, "b", "exact"), newest])) == 4
    selected = transport.next_history(
        [("old", "small", "old"), ("a" * 65529, "b", "too-large"), newest]
    )
    assert [turn.content for turn in selected] == ["中", "😀"]
    assert transport.next_history([]) == []


class Response(io.BytesIO):
    def __init__(self, body, *, status=200, headers=None, declared_extra=0):
        super().__init__(body)
        self.status = status
        self.headers = headers or {}
        self.length = len(body) + declared_extra

    def getheader(self, name, default=None):
        return self.headers.get(name, default)

    def readline(self, limit=-1):
        value = super().readline(limit)
        self.length -= len(value)
        return value


def sse(request_id="ticket", conversation_id="conversation"):
    messages = [
        (
            "accepted",
            {"request_id": request_id, "conversation_id": conversation_id, "traceId": "trace"},
        )
    ]
    for event in events(request_id):
        kind = event.WhichOneof("event")
        messages.append(
            (kind, {"request_id": request_id, "data": transport.fields(getattr(event, kind))})
        )
    return "".join(
        f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
        for kind, data in messages
    ).encode()


@pytest.mark.parametrize(
    "body,ticket,extra,error",
    [
        (sse("other"), "ticket", 0, "SSE_REQUEST_ID_MISMATCH"),
        (sse() + sse(), "ticket", 0, "EVENT_AFTER_DONE"),
        (sse(), "ticket", 1, "TRUNCATED_HTTP_BODY"),
        (sse().rsplit(b"event: done", 1)[0], "ticket", 0, "MISSING_DONE"),
    ],
)
def test_gateway_rejects_ticket_mismatch_duplicate_done_and_truncated_http(
    body, ticket, extra, error
):
    client = transport.Gateway("http://127.0.0.1:1", "test-token", "ws", "kb")
    posted = []
    response = Response(
        body,
        headers={"X-Request-Id": ticket, "Content-Type": "text/event-stream"},
        declared_extra=extra,
    )
    client._post = lambda *a, **kw: posted.append(a) or response
    receipt = client.answer("conversation", "自编问题")
    assert not receipt["ok"] and receipt["error"] == error and len(posted) == 1


def test_gateway_real_loopback_utf8_reuses_connection_and_never_follows_redirect():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            body = json.loads(raw.decode("utf-8"))
            requests.append(
                (self.client_address, self.path, raw, body, self.headers["Authorization"])
            )
            if self.path.endswith("/answers"):
                result, content_type = sse(), "text/event-stream; charset=utf-8"
            else:
                result = json.dumps(
                    {
                        "data": {
                            "id": "conversation",
                            "workspace_id": "ws",
                            "knowledge_base_id": "kb",
                        }
                    }
                ).encode()
                content_type = "application/json"
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("X-Request-Id", "ticket")
            self.send_header("Content-Length", str(len(result)))
            self.end_headers()
            self.wfile.write(result)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client = transport.Gateway(f"http://127.0.0.1:{server.server_port}", "test-token", "ws", "kb")
    try:
        conversation = client.create_conversation()
        receipt = client.answer(conversation, "营业收入是多少？😀")
        assert receipt["ok"] and receipt["request_id"] == "ticket"
        assert receipt["assistant_text"] == "自编结论\n自编缺项"
        assert requests[0][0] == requests[1][0]  # Same TCP connection.
        assert "营业收入是多少？😀".encode() in requests[1][2]
        assert requests[1][3] == {
            "question": "营业收入是多少？😀",
            "strategy": "fixed",
            "support_check": False,
        }
        assert requests[1][4] == "Bearer test-token"
    finally:
        client.close()
        server.shutdown()
        server.server_close()
        thread.join(5)

    redirected = transport.Gateway("http://127.0.0.1:1", "test-token", "ws", "kb")
    requests.clear()
    redirected._post = lambda *a, **kw: (
        requests.append(a)
        or Response(
            b"", status=307, headers={"X-Request-Id": "ticket", "Location": "http://example.com"}
        )
    )
    assert redirected.answer("conversation", "自编问题")["error"] == "ANSWER_HTTP_FAILED"
    assert len(requests) == 1
