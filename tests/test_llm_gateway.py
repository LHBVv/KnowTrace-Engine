"""Synthetic compatible gateway contracts; no model or external service."""

import json
import os
import sys
import threading
import time
import unittest
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import MagicMock, patch

from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.config import LocalSettings
from kb_agent.llm import openai_compatible as gateway
from kb_agent.llm.gateway import MAX_JSON_BYTES, GatewayError
from kb_agent.llm.openai_compatible import OpenAICompatibleGateway
from kb_agent.llm.structured_output import schema_response_format


def payload():
    return {
        "model": "synthetic-local",
        "messages": [{"role": "user", "content": "自编问题与证据"}],
        "max_tokens": 8,
        "temperature": 0.2,
        "seed": 42,
        "response_format": schema_response_format({"type": "object"}, "synthetic"),
    }


def settings(**overrides):
    values = dict(
        model_alias="synthetic-local",
        llm_base_url="http://127.0.0.1:8080/v1",
        llm_auth="none",
        llm_send_seed=True,
        context_tokens=8192,
        max_output_tokens=8,
        repair_max_tokens=4,
    )
    values.update(overrides)
    return LocalSettings(**values)


def connection(result=None, *, raw=None, status=200, failure=None):
    conn = MagicMock()
    conn.getresponse.return_value.status = status
    conn.getresponse.return_value.read.return_value = (
        raw if raw is not None else json.dumps(result or {}).encode("utf-8")
    )
    if failure:
        conn.getresponse.side_effect = failure
    return conn


class GatewayTests(unittest.TestCase):
    def test_exact_budget_uses_same_payload_for_one_completion(self):
        request = payload()
        original = deepcopy(request)
        client = OpenAICompatibleGateway(settings())
        measured = client.measure_bounded(request, token_limit=8192, deadline=time.monotonic() + 10)
        response = {"choices": [{"finish_reason": "stop", "message": {"content": "{}"}}]}
        conn = connection(response)
        with patch.object(gateway, "HTTPConnection", return_value=conn) as factory:
            result, metadata = client.complete_bounded(
                request,
                token_limit=measured["input_tokens"] + measured["output_budget"],
                deadline=time.monotonic() + 10,
            )
        self.assertEqual(result, response)
        self.assertEqual(request, original)
        self.assertEqual(metadata["input_tokens"], measured["input_tokens"])
        self.assertEqual(factory.call_count, 1)
        conn.close.assert_called_once()
        self.assertEqual(conn.request.call_args.args, ("POST", "/v1/chat/completions"))
        self.assertEqual(json.loads(conn.request.call_args.kwargs["body"]), original)
        self.assertNotIn("Authorization", conn.request.call_args.kwargs["headers"])

    def test_context_overflow_never_truncates_or_generates(self):
        request = payload()
        original = deepcopy(request)
        measured = OpenAICompatibleGateway(settings()).measure_bounded(
            request, token_limit=8192, deadline=time.monotonic() + 10
        )
        context = measured["input_tokens"] + measured["output_budget"] - 1
        with (
            patch.object(gateway, "HTTPConnection") as factory,
            self.assertRaises(GatewayError) as caught,
        ):
            OpenAICompatibleGateway(settings(context_tokens=context)).complete(request)
        self.assertEqual(caught.exception.code, "LLM_CONTEXT_EXCEEDED")
        factory.assert_not_called()
        self.assertEqual(request, original)

    def test_invalid_payloads_fail_before_network(self):
        changes = [
            {"model": "other-model"},
            {"stream": True},
            {"stream": 0},
            {"n": 2},
            {"max_tokens": True},
            {"max_tokens": -1},
            {"max_tokens": 9},
            {"temperature": float("nan")},
            {"temperature": 10**400},
            {"temperature": True},
            {"seed": -1},
            {"messages": []},
            {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]},
            {"messages": [{"role": "user", "content": " "}]},
            {"response_format": {"type": "json_schema", "schema": {"type": "object"}}},
            {"response_format": schema_response_format({"type": "array"}, "synthetic")},
            {"messages": [{"role": "user", "content": "\ud800"}]},
        ]
        for change in changes:
            with (
                self.subTest(change=list(change)),
                patch.object(gateway, "HTTPConnection") as factory,
                self.assertRaises(GatewayError) as caught,
            ):
                OpenAICompatibleGateway(settings()).complete(payload() | change)
            factory.assert_not_called()
            self.assertEqual(caught.exception.code, "LLM_REQUEST_INVALID")

    def test_oversized_request_is_rejected_before_network(self):
        request = payload()
        request["messages"][0]["content"] = "x" * MAX_JSON_BYTES
        with patch.object(gateway, "HTTPConnection") as factory, self.assertRaises(GatewayError):
            OpenAICompatibleGateway(settings()).complete(request)
        factory.assert_not_called()

    def test_generation_is_never_retried_even_on_503_or_read_timeout(self):
        read_timeout = connection()
        read_timeout.getresponse.return_value.read.side_effect = TimeoutError("private")
        for conn, code in (
            (connection(status=503), "LLM_NOT_READY"),
            (connection(failure=TimeoutError("private")), "LLM_TIMEOUT"),
            (connection(failure=OSError("private")), "LLM_CONNECTION_FAILED"),
            (read_timeout, "LLM_TIMEOUT"),
        ):
            with (
                self.subTest(code=code),
                patch.object(gateway, "HTTPConnection", return_value=conn) as factory,
                self.assertRaises(GatewayError) as caught,
            ):
                OpenAICompatibleGateway(settings()).complete(payload())
            self.assertEqual(factory.call_count, 1)
            self.assertEqual(caught.exception.code, code)
            self.assertNotIn("private", str(caught.exception))
            conn.close.assert_called_once()

    def test_nonretryable_errors_and_nonobject_json(self):
        for conn, code in (
            (connection(status=307), "LLM_HTTP_ERROR"),
            (connection(status=400), "LLM_HTTP_ERROR"),
            (connection(status=500), "LLM_HTTP_ERROR"),
            (connection(raw=b"private"), "LLM_RESPONSE_INVALID"),
            (connection(raw=b"[]"), "LLM_RESPONSE_INVALID"),
            (connection(raw=b'{"x": NaN}'), "LLM_RESPONSE_INVALID"),
            (connection(raw=b"\xff"), "LLM_RESPONSE_INVALID"),
            (connection(raw=b"x" * (MAX_JSON_BYTES + 1)), "LLM_RESPONSE_TOO_LARGE"),
        ):
            with (
                self.subTest(code=code),
                patch.object(gateway, "HTTPConnection", return_value=conn) as factory,
                self.assertRaises(GatewayError) as caught,
            ):
                OpenAICompatibleGateway(settings()).complete(payload())
            self.assertEqual(caught.exception.code, code)
            self.assertEqual(factory.call_count, 1)
            self.assertNotIn("private", str(caught.exception))

    def test_timeout_settings_validation(self):
        for value in (0, 601, True):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                settings(llm_timeout_seconds=value)

    def test_payload_snapshot_is_detached_before_connect(self):
        request = payload()
        original = deepcopy(request)
        conn = connection({"synthetic": True})
        conn.connect.side_effect = lambda: request["messages"][0].update(content="changed")
        with patch.object(gateway, "HTTPConnection", return_value=conn):
            result = OpenAICompatibleGateway(settings()).complete(request)
        self.assertEqual(result, {"synthetic": True})
        self.assertEqual(json.loads(conn.request.call_args.kwargs["body"]), original)
        self.assertNotEqual(request, original)

    def test_real_loopback_http_contract_ignores_proxy_environment(self):
        seen = []
        response = {"choices": [{"finish_reason": "length"}]}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                seen.append((self.command, self.path, body, self.headers.get("Authorization")))
                raw = json.dumps(response).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            with patch.dict(
                os.environ,
                {"HTTP_PROXY": "http://127.0.0.1:1", "HTTPS_PROXY": "http://127.0.0.1:1"},
            ):
                result = OpenAICompatibleGateway(
                    settings(llm_base_url=f"http://127.0.0.1:{server.server_port}/v1")
                ).complete(payload())
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=5)
        self.assertEqual(result, response)
        self.assertEqual([row[1] for row in seen], ["/v1/chat/completions"])
        self.assertIsNone(seen[0][3])
        self.assertEqual(json.loads(seen[0][2]), payload())


if __name__ == "__main__":
    unittest.main()
