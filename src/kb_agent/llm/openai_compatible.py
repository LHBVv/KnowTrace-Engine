"""Bounded OpenAI-compatible text/JSON and single-function calls.

Only an explicitly configured endpoint and authentication mode are used. No
provider discovery, redirects, proxy environment or retry of generation occurs.
"""

import ipaddress
import json
import math
import os
import re
import socket
import threading
import time
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from urllib.parse import urlsplit

from kb_agent.llm import calls as model_calls
from kb_agent.llm.gateway import (
    MAX_JSON_BYTES,
    GatewayError,
    _CompletionControl,
    _encode,
    _reject_constant,
)
from kb_agent.llm.input_tokens import PROFILE_SOURCE, count_input_tokens
from kb_agent.llm.usage import completion_metadata

REASONING_EFFORTS = frozenset({"none", "minimal", "low", "medium", "high"})
_FUNCTION_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _endpoint(base_url):
    """Validate again at the transport boundary; never include the URL in errors."""
    try:
        if type(base_url) is not str or any(ord(c) <= 32 or ord(c) >= 127 for c in base_url):
            raise ValueError
        parsed = urlsplit(base_url)
        if (
            parsed.scheme not in {"https", "http"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
            or "\\" in base_url
            or "%" in parsed.netloc
            or any(part in {".", ".."} for part in parsed.path.split("/"))
            or "//" in parsed.path
        ):
            raise ValueError
        port = parsed.port
        if port is not None and not 1 <= port <= 65535:
            raise ValueError
        if parsed.scheme == "http" and parsed.hostname != "localhost":
            if not ipaddress.ip_address(parsed.hostname).is_loopback:
                raise ValueError
        return parsed.scheme, parsed.hostname, port, parsed.path.rstrip("/")
    except (TypeError, ValueError):
        raise GatewayError("LLM_CONFIGURATION_REQUIRED") from None


def _key_name(settings):
    name = settings.llm_api_key_env
    if type(name) is not str or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,127}", name) is None:
        raise GatewayError("LLM_CONFIGURATION_REQUIRED")
    return name


def _auth_mode(settings, host):
    mode = settings.llm_auth
    if mode == "env":
        return mode
    if mode == "none":
        try:
            if host == "localhost" or ipaddress.ip_address(host).is_loopback:
                return mode
        except ValueError:
            pass
    raise GatewayError("LLM_CONFIGURATION_REQUIRED")


class OpenAICompatibleTransport:
    """One request, with a shared absolute deadline covering connect and body IO."""

    def __init__(self, settings, control):
        self.settings = settings
        self.control = control
        self.scheme, self.host, self.port, self.prefix = _endpoint(settings.llm_base_url)
        self.auth = _auth_mode(settings, self.host)

    def _connect(self, connection):
        # DNS/TLS may block inside connect on some platforms. A daemon may finish
        # connecting after cancellation, but it can only close, never send a POST.
        done, abandoned = threading.Event(), threading.Event()
        failure = []

        def connect():
            try:
                connection.connect()
            except Exception as exc:
                failure.append(exc)
            finally:
                if abandoned.is_set():
                    connection.close()
                done.set()

        worker = threading.Thread(target=connect, daemon=True)
        worker.start()
        try:
            while not done.wait(0.02):
                self.control.check()
            self.control.check()
            if failure:
                raise failure[0]
        except BaseException:
            abandoned.set()
            connection.close()
            raise

    def request_json(self, payload):
        body = _encode(payload)
        control = self.control
        control.check()
        headers = {"Content-Type": "application/json"}
        if self.auth == "env":
            key = os.environ.get(_key_name(self.settings))
            if (
                type(key) is not str
                or not 1 <= len(key) <= 4096
                or any(ord(c) <= 32 or ord(c) >= 127 for c in key)
            ):
                raise GatewayError("LLM_CONFIGURATION_REQUIRED")
            headers["Authorization"] = "Bearer " + key
        cls = HTTPSConnection if self.scheme == "https" else HTTPConnection
        connection = cls(
            self.host,
            self.port,
            timeout=min(self.settings.llm_timeout_seconds, max(0.001, control.remaining())),
        )
        stop = threading.Event()
        watcher = None
        interrupted = []
        try:
            self._connect(connection)
            connection.sock.settimeout(
                min(self.settings.llm_timeout_seconds, max(0.001, control.remaining()))
            )
            connected_socket = connection.sock

            def watch():
                while not stop.wait(0.02):
                    try:
                        control.check()
                    except GatewayError as exc:
                        interrupted.append(exc.code)
                        try:
                            connected_socket.shutdown(socket.SHUT_RDWR)
                        except OSError:
                            pass
                        return

            watcher = threading.Thread(target=watch, daemon=True)
            watcher.start()
            control.check()
            if control.observer is not None:
                control.observer(True)
            control.check()
            model_calls.mark_submitted()
            connection.request(
                "POST",
                self.prefix + "/chat/completions",
                body=body,
                headers=headers,
            )
            response = connection.getresponse()
            # Never read provider error bodies: their echoes may contain prompts,
            # credentials or URLs. Fixed status mapping is deliberately coarse.
            if response.status != 200:
                # A definite HTTP response ended this request. Preserve the
                # conservative token reservation without marking a lost call.
                if control.observer is not None:
                    control.observer(False)
                if response.status in {401, 403}:
                    code = "LLM_AUTH_FAILED"
                elif response.status == 429:
                    code = "LLM_RATE_LIMITED"
                elif response.status == 503:
                    code = "LLM_NOT_READY"
                else:
                    code = "LLM_HTTP_ERROR"
                raise GatewayError(code)
            raw = response.read(MAX_JSON_BYTES + 1)
            if interrupted:
                # On POSIX the watcher's shutdown ends a blocked read with a short body
                # rather than an error; the stop reason, not the truncated JSON, decides.
                raise GatewayError(interrupted[0])
            if len(raw) > MAX_JSON_BYTES:
                raise GatewayError("LLM_RESPONSE_TOO_LARGE")
            model_calls.capture_body(raw)
            result = json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)
            if type(result) is not dict:
                raise GatewayError("LLM_RESPONSE_INVALID")
            if control.observer is not None:
                control.observer(False)
            control.check()
            return result
        except TimeoutError:
            control.check()
            raise GatewayError("LLM_TIMEOUT") from None
        except (OSError, HTTPException):
            if interrupted:
                raise GatewayError(interrupted[0]) from None
            control.check()
            raise GatewayError("LLM_CONNECTION_FAILED") from None
        except GatewayError:
            raise
        except (UnicodeError, ValueError, RecursionError):
            raise GatewayError("LLM_RESPONSE_INVALID") from None
        finally:
            stop.set()
            connection.close()
            if watcher is not None:
                watcher.join(timeout=0.2)


class OpenAICompatibleGateway:
    """A non-streaming compatible gateway; readiness is configuration only.

    Input tokens use the configured offline counter, with a conservative UTF-8
    fallback. A profile with a margin is not a provider tokenizer measurement.
    Providers with different templates may reject a request; such errors never
    trigger another POST.
    """

    usage_accounting = True

    def __init__(self, settings):
        self.settings = settings
        self._profile_disabled = threading.Event()

    def ready(self):
        """No network or secret-value access; does not prove authentication."""
        try:
            _, host, _, _ = _endpoint(self.settings.llm_base_url)
            return (
                _auth_mode(self.settings, host) == "none" or _key_name(self.settings) in os.environ
            )
        except GatewayError:
            return False

    def _snapshot(self, payload):
        request = json.loads(_encode(payload))
        if (
            request.keys()
            - {
                "model",
                "messages",
                "max_tokens",
                "temperature",
                "seed",
                "response_format",
                "stream",
                "tools",
                "tool_choice",
                "parallel_tool_calls",
            }
            or request.get("model") != self.settings.model_alias
            or request.get("stream", False) is not False
            or type(request.get("max_tokens")) is not int
            or not 0 < request["max_tokens"] <= self.settings.max_output_tokens
        ):
            raise GatewayError("LLM_REQUEST_INVALID")
        for field, low, high in (("temperature", 0, 2), ("seed", 0, 2**32 - 1)):
            if field in request and (
                type(request[field]) not in ((int,) if field == "seed" else (int, float))
                or not low <= request[field] <= high
                or not math.isfinite(request[field])
            ):
                raise GatewayError("LLM_REQUEST_INVALID")
        tools = request.get("tools")
        names = self._tools(tools) if tools is not None else set()
        self._messages(request.get("messages"), names)
        if names:
            # Parallel calls only where the caller declares it can take a batch (#40).
            parallel = request.get("parallel_tool_calls", False)
            if "response_format" in request or type(parallel) is not bool:
                raise GatewayError("LLM_TOOL_UNSUPPORTED")
            choice = request.get("tool_choice", "auto")
            if type(choice) is str:
                valid = choice in {"auto", "none", "required"}
            else:
                valid = (
                    type(choice) is dict
                    and set(choice) == {"type", "function"}
                    and choice["type"] == "function"
                    and type(choice["function"]) is dict
                    and set(choice["function"]) == {"name"}
                    and type(choice["function"]["name"]) is str
                    and choice["function"]["name"] in names
                )
            if not valid:
                raise GatewayError("LLM_TOOL_UNSUPPORTED")
            request["parallel_tool_calls"] = parallel
        else:
            if {"tool_choice", "parallel_tool_calls", "tools"} & request.keys():
                raise GatewayError("LLM_TOOL_UNSUPPORTED")
            fmt = request.get("response_format")
            if (
                type(fmt) is not dict
                or set(fmt) != {"type", "json_schema"}
                or fmt["type"] != "json_schema"
                or type(fmt["json_schema"]) is not dict
            ):
                raise GatewayError("LLM_REQUEST_INVALID")
            schema = fmt["json_schema"]
            if (
                set(schema) != {"name", "strict", "schema"}
                or type(schema["name"]) is not str
                or not schema["name"].strip()
                or schema["strict"] is not True
                or type(schema["schema"]) is not dict
                or schema["schema"].get("type") != "object"
            ):
                raise GatewayError("LLM_REQUEST_INVALID")
            if self.settings.llm_response_format == "json_object":
                # JSON mode does not carry a schema. Append the application-owned
                # contract to the last leading system message; some providers lose
                # its structure when given a separate system message. The caller
                # still validates the answer; this is no schema guarantee.
                contract_position = next(
                    (
                        index
                        for index, message in enumerate(request["messages"])
                        if message["role"] != "system"
                    ),
                    len(request["messages"]),
                )
                instruction = (
                    "Return only a JSON object that conforms to the complete JSON Schema "
                    "below. Do not include commentary or Markdown.\nJSON Schema:\n"
                    + json.dumps(
                        schema["schema"],
                        ensure_ascii=False,
                        allow_nan=False,
                        separators=(",", ":"),
                    )
                )
                if contract_position:
                    request["messages"][contract_position - 1]["content"] += "\n\n" + instruction
                else:
                    request["messages"].insert(0, {"role": "system", "content": instruction})
                request["response_format"] = {"type": "json_object"}
        thinking = getattr(self.settings, "llm_thinking", None)
        if thinking is not None:
            if type(thinking) is not str or thinking not in {"enabled", "disabled"}:
                raise GatewayError("LLM_CONFIGURATION_REQUIRED")
            request["thinking"] = {"type": thinking}
        # OpenAI reasoning models (#57 judge): the effort is sent only when configured, and
        # never together with DeepSeek's thinking switch.
        effort = getattr(self.settings, "llm_reasoning_effort", None)
        if effort is not None:
            if thinking is not None or type(effort) is not str or effort not in REASONING_EFFORTS:
                raise GatewayError("LLM_CONFIGURATION_REQUIRED")
            request["reasoning_effort"] = effort
        request.pop("stream", None)
        if not self.settings.llm_send_seed:
            request.pop("seed", None)
        # Such models accept only their default temperature; omit it when so configured.
        if getattr(self.settings, "llm_send_temperature", True) is False:
            request.pop("temperature", None)
        if self.settings.llm_max_tokens_field != "max_tokens":
            request[self.settings.llm_max_tokens_field] = request.pop("max_tokens")
        _encode(request)
        return request

    @staticmethod
    def _tools(tools):
        if type(tools) is not list or not 1 <= len(tools) <= 32:
            raise GatewayError("LLM_TOOL_UNSUPPORTED")
        names = set()
        for tool in tools:
            function = tool.get("function") if type(tool) is dict else None
            if (
                type(tool) is not dict
                or set(tool) != {"type", "function"}
                or tool["type"] != "function"
                or type(function) is not dict
                or function.keys() - {"name", "description", "parameters", "strict"}
                or type(function.get("name")) is not str
                or _FUNCTION_NAME.fullmatch(function["name"]) is None
                or function["name"] in names
                or type(function.get("parameters")) is not dict
                or function["parameters"].get("type") != "object"
                or "description" in function
                and type(function["description"]) is not str
                or "strict" in function
                and type(function["strict"]) is not bool
            ):
                raise GatewayError("LLM_TOOL_UNSUPPORTED")
            names.add(function["name"])
        return names

    @staticmethod
    def _messages(messages, names):
        if type(messages) is not list or not messages:
            raise GatewayError("LLM_REQUEST_INVALID")
        pending = None
        seen_ids = set()
        for message in messages:
            if type(message) is not dict or type(message.get("role")) is not str:
                raise GatewayError("LLM_REQUEST_INVALID")
            role = message["role"]
            if role == "tool":
                if (
                    not names
                    or set(message) != {"role", "content", "tool_call_id"}
                    or pending is None
                    or message["tool_call_id"] != pending
                    or type(message["content"]) is not str
                ):
                    raise GatewayError("LLM_TOOL_UNSUPPORTED")
                pending = None
            elif role == "assistant" and "tool_calls" in message:
                calls = message["tool_calls"]
                if (
                    not names
                    or pending is not None
                    or message.keys() - {"role", "content", "tool_calls"}
                    or message.get("content") is not None
                    and type(message["content"]) is not str
                    or type(calls) is not list
                    or len(calls) != 1
                ):
                    raise GatewayError("LLM_TOOL_UNSUPPORTED")
                call = calls[0]
                function = call.get("function") if type(call) is dict else None
                if (
                    type(call) is not dict
                    or set(call) != {"id", "type", "function"}
                    or call["type"] != "function"
                    or type(call["id"]) is not str
                    or not call["id"]
                    or len(call["id"]) > 256
                    or call["id"] in seen_ids
                    or type(function) is not dict
                    or set(function) != {"name", "arguments"}
                    or type(function["name"]) is not str
                    or function["name"] not in names
                    or type(function["arguments"]) is not str
                ):
                    raise GatewayError("LLM_TOOL_UNSUPPORTED")
                pending = call["id"]
                seen_ids.add(pending)
            elif (
                pending is not None
                or role not in {"system", "user", "assistant"}
                or set(message) != {"role", "content"}
                or type(message["content"]) is not str
                or not message["content"].strip()
            ):
                raise GatewayError("LLM_REQUEST_INVALID")
        if pending is not None:
            raise GatewayError("LLM_TOOL_UNSUPPORTED")

    def _preflight(self, payload, control):
        control.check()
        _, host, _, _ = _endpoint(self.settings.llm_base_url)
        _auth_mode(self.settings, host)
        started = time.monotonic()
        request = self._snapshot(payload)
        count, source = count_input_tokens(
            request, self.settings, profile_disabled=self._profile_disabled.is_set()
        )
        budget = payload["max_tokens"]
        if count + budget > self.settings.context_tokens:
            raise GatewayError("LLM_CONTEXT_EXCEEDED")
        if count + budget > control.token_limit:
            raise GatewayError("LLM_TOKEN_BUDGET_EXCEEDED")
        control.check()
        return request, dict(
            input_tokens=count,
            input_tokens_source=source,
            output_budget=budget,
            context_tokens=self.settings.context_tokens,
            preflight_ms=round((time.monotonic() - started) * 1000),
        )

    def complete(self, payload):
        response, _ = self.complete_with_metadata(payload)
        return response

    def complete_with_metadata(self, payload):
        return self.complete_bounded(
            payload,
            token_limit=min(self.settings.context_tokens, 256 * 1024),
            deadline=time.monotonic() + self.settings.llm_timeout_seconds,
        )

    def measure_bounded(self, payload, *, token_limit, deadline, cancelled=None):
        control = _CompletionControl(token_limit, deadline, cancelled)
        _, metadata = self._preflight(payload, control)
        return metadata

    def complete_bounded(self, payload, *, token_limit, deadline, cancelled=None, observer=None):
        control = _CompletionControl(token_limit, deadline, cancelled, observer)
        request, metadata = self._preflight(payload, control)
        transport = OpenAICompatibleTransport(self.settings, control)
        started = time.monotonic()
        response = transport.request_json(request)
        metadata["generation_ms"] = round((time.monotonic() - started) * 1000)
        # Preserve raw responses for caller validation, including truncation and
        # invalid answer content. Usage parsing must never trigger a retry.
        completed = completion_metadata(response, metadata)
        if (
            completed["input_tokens_source"] == PROFILE_SOURCE
            and completed["usage_source"] == "provider"
            and completed["usage_prompt_tokens"] > completed["input_tokens"]
        ):
            # A mismatch may indicate server-template or alias drift. Disable
            # this profile for this gateway; never resend the request or learn
            # a smaller coefficient from provider usage.
            self._profile_disabled.set()
        return response, completed
