"""Reusable direct TLS gRPC and loopback HTTP/SSE clients for K8 fixed-flow pairs.

Credentials and answer text stay in process. This module writes no files, logs no
payloads, reads no settings or corpus, and never retries an Answer. Receipt answer
fields are for the runner's history handling, not for a public summary.
"""

import http.client
import json
import math
import re
import sys
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit

import grpc
from google.protobuf.json_format import MessageToDict, ParseDict, ParseError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from knowtrace.engine.v1 import engine_pb2 as pb  # noqa: E402
from knowtrace.engine.v1.engine_pb2_grpc import EngineServiceStub  # noqa: E402

IDENTIFIER = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")
MAX_EVENT_BYTES = 4 * 1024 * 1024
MAX_STREAM_BYTES = 16 * 1024 * 1024
MAX_EVENTS = 4096
EVENTS = {"stage", "citation", "evidence_found", "claim_checked", "done", "delta"}


class TransportError(ValueError):
    """A fixed diagnostic code; never include remote messages or credentials."""


def require(condition, code):
    if not condition:
        raise TransportError(code)


def identifier(value):
    return type(value) is str and IDENTIFIER.fullmatch(value) is not None


def valid_token(value):
    return type(value) is str and 0 < len(value) <= 4096 and all(32 < ord(c) < 127 for c in value)


def fields(message):
    return MessageToDict(message, preserving_proto_field_name=True, use_integers_for_enums=True)


def assistant_text(result):
    """The same history text that the Go conversation service saves, in frozen order."""
    return "\n".join([claim.text for claim in result.claims] + list(result.missing_info))


def next_history(completed_pairs):
    """Go's history window from chronological successful (question, text, ID) tuples.

    The database takes only the latest ten successful pairs. Selection then walks
    backwards, stops at the first pair exceeding 64 KiB in total, and restores
    chronological order. It neither skips an oversized pair nor strips any text.
    """
    chosen, size = [], 0
    for pair in reversed(list(completed_pairs)[-10:]):
        require(type(pair) in (tuple, list) and len(pair) == 3, "INVALID_HISTORY")
        question, answer, request_id = pair
        require(
            type(question) is str and type(answer) is str and identifier(request_id),
            "INVALID_HISTORY",
        )
        try:
            size += len(question.encode("utf-8")) + len(answer.encode("utf-8"))
        except UnicodeError:
            raise TransportError("INVALID_HISTORY") from None
        if size > 65536:
            break
        chosen.append((question, answer, request_id))
    history = []
    for question, answer, request_id in reversed(chosen):
        history.extend(
            [
                pb.Turn(role=pb.ROLE_USER, content=question),
                pb.Turn(role=pb.ROLE_ASSISTANT, content=answer, request_id=request_id),
            ]
        )
    return history


class _Stream:
    def __init__(self):
        self.done = None
        self.citations, self.checked = [], []
        self.previews = self.events = self.bytes = 0
        self.before_generation = True

    def accept(self, event):
        self.events += 1
        self.bytes += event.ByteSize()
        require(self.events <= MAX_EVENTS and self.bytes <= MAX_STREAM_BYTES, "STREAM_TOO_LARGE")
        require(self.done is None, "EVENT_AFTER_DONE")
        kind = event.WhichOneof("event")
        require(kind or event.ByteSize(), "EMPTY_EVENT")
        if kind is None:
            return  # Nonempty future events are allowed by the v0 contract.
        if self.checked:
            require(kind in {"claim_checked", "done"}, "EVENT_AFTER_CHECKED_CLAIM")
        if kind == "delta":
            raise TransportError("UNEXPECTED_DELTA")
        if kind == "stage" and event.stage.name in {"generation", "generate", "citation"}:
            self.before_generation = False
        elif kind == "evidence_found":
            require(self.before_generation and self.previews == 0, "INVALID_EVIDENCE_FOUND")
            self.previews += 1
        elif kind == "citation":
            self.before_generation = False
            self.citations.append(event.citation)
        elif kind == "claim_checked":
            item = event.claim_checked
            require(item.index == len(self.checked), "CHECKED_CLAIM_ORDER")
            self.checked.append((item.text, list(item.evidence_ids)))
        elif kind == "done":
            self.done = event.done

    def result(self, request_id, elapsed_ns):
        require(self.done is not None, "MISSING_DONE")
        done, result = self.done, self.done.result
        require(done.request_id == request_id, "DONE_ID_MISMATCH")
        require(
            done.finish_reason in {pb.FINISH_REASON_STOP, pb.FINISH_REASON_LENGTH},
            "INVALID_FINISH_REASON",
        )
        require(
            result.actual_strategy == pb.STRATEGY_FAST and not result.fallback_reason_code,
            "UNEXPECTED_STRATEGY",
        )
        require(all(item.strip() for item in result.missing_info), "INVALID_MISSING_INFO")
        if result.status == pb.ANSWER_STATUS_SUPPORTED:
            require(result.claims, "SUPPORTED_WITHOUT_CLAIMS")
        else:
            require(
                result.status == pb.ANSWER_STATUS_INSUFFICIENT
                and result.missing_info
                and not result.claims,
                "INVALID_ANSWER_STATUS",
            )
        require(self.citations == list(result.citations), "CITATION_MISMATCH")
        ids = [item.evidence_id for item in self.citations]
        require(len(ids) == len(set(ids)) and all(ids), "INVALID_CITATION_ID")
        used = set()
        for claim in result.claims:
            refs = list(claim.evidence_ids)
            require(
                claim.text.strip()
                and refs
                and len(refs) == len(set(refs))
                and set(refs) <= set(ids),
                "INVALID_CLAIM",
            )
            used.update(refs)
        require(used == set(ids), "UNUSED_CITATION")
        if self.checked:
            require(
                self.checked == [(claim.text, list(claim.evidence_ids)) for claim in result.claims],
                "CHECKED_CLAIM_MISMATCH",
            )
        return {
            "ok": True,
            "request_id": request_id,
            "answer_elapsed_ns": elapsed_ns,
            "answer": fields(result),
            "assistant_text": assistant_text(result),
            "model_usage": [fields(usage) for usage in done.model_usage],
            "citation_count": len(ids),
            "evidence_found_count": self.previews,
            "checked_claim_count": len(self.checked),
        }


def failure(code, request_id, started, **extra):
    return {
        "ok": False,
        "request_id": request_id,
        "answer_elapsed_ns": time.monotonic_ns() - started,
        "error": code,
        **extra,
    }


class Direct:
    def __init__(self, target, cert, token, workspace, kb, *, timeout=120):
        require(identifier(workspace) and identifier(kb), "INVALID_SCOPE")
        require(valid_token(token), "INVALID_TOKEN")
        require(math.isfinite(timeout) and timeout > 0, "INVALID_TIMEOUT")
        roots = cert if isinstance(cert, bytes) else Path(cert).read_bytes()
        require(roots, "EMPTY_CA_CERT")
        credentials = grpc.composite_channel_credentials(
            grpc.ssl_channel_credentials(roots), grpc.access_token_call_credentials(token)
        )
        self._channel = grpc.secure_channel(
            target,
            credentials,
            options=[
                ("grpc.enable_retries", 0),
                ("grpc.max_receive_message_length", MAX_EVENT_BYTES),
            ],
        )
        self._stub = EngineServiceStub(self._channel)
        self.workspace, self.kb, self.timeout = workspace, kb, timeout

    def answer(self, question, history=(), *, request_id=None, trace_id=None):
        request_id = uuid.uuid4().hex if request_id is None else request_id
        trace_id = uuid.uuid4().hex if trace_id is None else trace_id
        require(identifier(request_id) and identifier(trace_id), "INVALID_REQUEST_ID")
        request = pb.AnswerRequest(
            request_id=request_id,
            workspace_id=self.workspace,
            knowledge_base_ids=[self.kb],
            question=question,
            strategy=pb.STRATEGY_FAST,
            support_check=False,
            history=history,
        )
        stream = _Stream()
        started = time.monotonic_ns()
        rpc = None
        try:
            rpc = self._stub.Answer(
                request, metadata=[("x-trace-id", trace_id)], timeout=self.timeout
            )
            for event in rpc:
                stream.accept(event)
            elapsed_ns = time.monotonic_ns() - started  # Successful RPC EOF, before validation.
            return {**stream.result(request_id, elapsed_ns), "trace_id": trace_id}
        except TransportError as exc:
            if callable(getattr(rpc, "cancel", None)):
                rpc.cancel()
            return failure(str(exc), request_id, started, trace_id=trace_id)
        except grpc.RpcError as exc:
            return failure(
                "RPC_FAILED", request_id, started, trace_id=trace_id, grpc_status=exc.code().name
            )

    def close(self):
        self._channel.close()


def _sse_events(response):
    event, data, size, total, count = "", [], 0, 0, 0
    while True:
        raw = response.readline(MAX_EVENT_BYTES + 1)
        if not raw:
            break
        total += len(raw)
        size += len(raw)
        require(len(raw) <= MAX_EVENT_BYTES and size <= MAX_EVENT_BYTES, "EVENT_TOO_LARGE")
        require(total <= MAX_STREAM_BYTES, "STREAM_TOO_LARGE")
        line = raw.decode("utf-8").rstrip("\r\n")
        if not line:
            if data:
                count += 1
                require(count <= MAX_EVENTS, "STREAM_TOO_LARGE")
                yield event or "message", json.loads("\n".join(data))
            event, data, size = "", [], 0
        elif not line.startswith(":"):
            name, _, value = line.partition(":")
            if value.startswith(" "):
                value = value[1:]
            if name == "event":
                event = value
            elif name == "data":
                data.append(value)
    require(not data and not event, "TRUNCATED_SSE_EVENT")
    # HTTPResponse.readline does not itself reject a short Content-Length body.
    require(response.length in (None, 0), "TRUNCATED_HTTP_BODY")


class Gateway:
    def __init__(self, base, token, workspace, kb, *, timeout=120):
        parsed = urlsplit(base)
        require(
            parsed.scheme in {"http", "https"}
            and parsed.hostname in {"127.0.0.1", "localhost", "::1"}
            and parsed.path in {"", "/"}
            and not (parsed.username or parsed.password or parsed.query or parsed.fragment),
            "LOOPBACK_URL_REQUIRED",
        )
        require(valid_token(token), "INVALID_TOKEN")
        require(identifier(workspace) and identifier(kb), "INVALID_SCOPE")
        require(math.isfinite(timeout) and timeout > 0, "INVALID_TIMEOUT")
        connection = (
            http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        )
        self._connection = connection(parsed.hostname, parsed.port, timeout=timeout)
        self._authorization = "Bearer " + token
        self.workspace, self.kb, self.timeout = workspace, kb, timeout

    def _post(self, path, body, *, sse=False):
        # http.client never follows redirects and performs no application-level retries.
        self._connection.request(
            "POST",
            path,
            json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
            {
                "Authorization": self._authorization,
                "Content-Type": "application/json; charset=utf-8",
                "Accept": "text/event-stream" if sse else "application/json",
            },
        )
        return self._connection.getresponse()

    def create_conversation(self, title="K8 固定流程配对"):
        try:
            response = self._post(
                f"/api/v1/workspaces/{self.workspace}/conversations",
                {"knowledge_base_id": self.kb, "title": title},
            )
            require(response.status == 200, "CONVERSATION_HTTP_FAILED")
            raw = response.read(MAX_EVENT_BYTES + 1)
            require(len(raw) <= MAX_EVENT_BYTES, "CONVERSATION_RESPONSE_TOO_LARGE")
            require(response.length in (None, 0), "TRUNCATED_HTTP_BODY")
            body = json.loads(raw.decode("utf-8"))
            require(
                type(body) is dict and type(body.get("data")) is dict,
                "INVALID_CONVERSATION_RESPONSE",
            )
            data = body["data"]
            require(
                identifier(data.get("id"))
                and data.get("workspace_id") == self.workspace
                and data.get("knowledge_base_id") == self.kb,
                "CONVERSATION_IDENTITY_MISMATCH",
            )
            response.close()
            return data["id"]
        except (TransportError, OSError, ValueError, http.client.HTTPException) as exc:
            self.close()
            if isinstance(exc, TransportError):
                raise
            raise TransportError("CONVERSATION_TRANSPORT_FAILED") from None

    def answer(self, conversation_id, question):
        require(identifier(conversation_id), "INVALID_CONVERSATION_ID")
        stream, request_id, trace_id, accepted = _Stream(), None, None, False
        started = time.monotonic_ns()
        try:
            response = self._post(
                f"/api/v1/workspaces/{self.workspace}/conversations/{conversation_id}/answers",
                {"question": question, "strategy": "fixed", "support_check": False},
                sse=True,
            )
            request_id = response.getheader("X-Request-Id")
            require(identifier(request_id), "MISSING_REQUEST_ID")
            require(response.status == 200, "ANSWER_HTTP_FAILED")
            require(
                response.getheader("Content-Type", "").split(";", 1)[0].strip().lower()
                == "text/event-stream",
                "SSE_CONTENT_TYPE_REQUIRED",
            )
            for kind, payload in _sse_events(response):
                require(stream.done is None, "EVENT_AFTER_DONE")
                require(type(payload) is dict, "INVALID_SSE_PAYLOAD")
                require(payload.get("request_id") == request_id, "SSE_REQUEST_ID_MISMATCH")
                if kind == "accepted":
                    require(not accepted, "DUPLICATE_ACCEPTED")
                    require(
                        payload.get("conversation_id") == conversation_id,
                        "ACCEPTED_CONVERSATION_MISMATCH",
                    )
                    trace = payload.get("traceId")
                    require(
                        type(trace) is str
                        and re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", trace) is not None,
                        "INVALID_TRACE_ID",
                    )
                    accepted, trace_id = True, trace
                    continue
                require(accepted, "MISSING_ACCEPTED")
                if kind == "error":
                    raise TransportError("SSE_ERROR")
                if kind not in EVENTS:
                    continue  # Ignore future event kinds; no retry/reconnect interpretation.
                require(type(payload.get("data")) is dict, "INVALID_SSE_PAYLOAD")
                event = pb.AnswerResponse()
                ParseDict(payload["data"], getattr(event, kind), ignore_unknown_fields=False)
                stream.accept(event)
            elapsed_ns = (
                time.monotonic_ns() - started
            )  # Includes clean EOF, not conversation setup.
            response.close()
            require(accepted, "MISSING_ACCEPTED")
            return {**stream.result(request_id, elapsed_ns), "trace_id": trace_id}
        except TransportError as exc:
            self.close()
            return failure(str(exc), request_id, started, trace_id=trace_id)
        except (OSError, ValueError, ParseError, http.client.HTTPException):
            self.close()
            return failure("HTTP_TRANSPORT_FAILED", request_id, started, trace_id=trace_id)

    def close(self):
        self._connection.close()
