"""Evaluate public material with Claude through Anthropic's official SDK.

Only the request a judge makes is accepted: a system prompt, one user message and a JSON
schema the reply must match, as quality_review builds it. The request is sent with the
SDK's ``messages.create`` and structured output (``output_config.format``); effort comes
from ``llm_reasoning_effort``. The reply is handed back in the OpenAI-compatible shape the
judge already reads (``choices[0].message.content``, ``finish_reason``, ``usage``), so the
review code and its call records do not change. Like the compatible gateway it never
resends a request: the SDK's own retries are turned off. The key is read from the
environment variable the settings name, at call time only; the SDK is imported then too,
so the engine and CI run without it (it is in the optional ``judge`` extra).
"""

import importlib
import os
import time

from kb_agent.llm.gateway import GatewayError, _CompletionControl, _encode
from kb_agent.llm.input_tokens import count_input_tokens
from kb_agent.llm.usage import completion_metadata

ACCEPTED = {"model", "messages", "max_tokens", "temperature", "seed", "stream", "response_format"}
# stop_reason -> the finish_reason the judge checks; anything else (a refusal) is not "stop".
FINISH = {"end_turn": "stop", "max_tokens": "length", "refusal": "refusal"}


def _client(api_key, timeout):
    sdk = importlib.import_module("anthropic")
    return sdk.Anthropic(api_key=api_key, max_retries=0, timeout=timeout)


def _status_code(exc):
    status = getattr(exc, "status_code", None)
    if status in (401, 403):
        return "LLM_AUTH_FAILED"
    if status == 429:
        return "LLM_RATE_LIMITED"
    if isinstance(status, int):
        return "LLM_HTTP_ERROR"
    name = type(exc).__name__
    if "Timeout" in name:
        return "LLM_TIMEOUT"
    return "LLM_CONNECTION_FAILED"


class AnthropicJudgeGateway:
    """complete_bounded with the compatible gateway's contract, for judge requests only."""

    usage_accounting = True

    def __init__(self, settings, client_factory=_client):
        self.settings = settings
        self._client_factory = client_factory

    def ready(self):
        """No network or secret-value access; does not prove authentication."""
        return self.settings.llm_api_key_env in os.environ

    def _request(self, payload):
        _encode(payload)  # size and JSON bounds, as for every model call
        if payload.keys() - ACCEPTED or payload.get("stream") not in (None, False):
            raise GatewayError("LLM_TOOL_UNSUPPORTED")
        messages = payload.get("messages")
        if (
            type(messages) is not list
            or len(messages) != 2
            or [m.get("role") for m in messages] != ["system", "user"]
            or not all(type(m.get("content")) is str for m in messages)
        ):
            raise GatewayError("LLM_REQUEST_INVALID")
        response_format = payload.get("response_format") or {}
        schema = (response_format.get("json_schema") or {}).get("schema")
        if response_format.get("type") != "json_schema" or type(schema) is not dict:
            raise GatewayError("LLM_REQUEST_INVALID")
        return dict(
            model=self.settings.model_alias,
            max_tokens=payload["max_tokens"],
            system=messages[0]["content"],
            messages=[dict(role="user", content=messages[1]["content"])],
            output_config=dict(
                format=dict(type="json_schema", schema=schema),
                effort=self.settings.llm_reasoning_effort,
            ),
        )

    def _preflight(self, payload, control):
        control.check()
        started = time.monotonic()
        request = self._request(payload)
        # Counted on the compatible shape: an upper bound, not Anthropic's tokenizer.
        count, source = count_input_tokens(
            {k: payload[k] for k in ("model", "messages", "max_tokens")}, self.settings
        )
        budget = payload["max_tokens"]
        if count + budget > self.settings.context_tokens:
            raise GatewayError("LLM_CONTEXT_EXCEEDED")
        if count + budget > control.token_limit:
            raise GatewayError("LLM_TOKEN_BUDGET_EXCEEDED")
        return request, dict(
            input_tokens=count,
            input_tokens_source=source,
            output_budget=budget,
            context_tokens=self.settings.context_tokens,
            preflight_ms=round((time.monotonic() - started) * 1000),
        )

    def measure_bounded(self, payload, *, token_limit, deadline, cancelled=None):
        control = _CompletionControl(token_limit, deadline, cancelled)
        _, metadata = self._preflight(payload, control)
        return metadata

    def complete(self, payload):
        response, _ = self.complete_with_metadata(payload)
        return response

    def complete_with_metadata(self, payload):
        return self.complete_bounded(
            payload,
            token_limit=min(self.settings.context_tokens, 256 * 1024),
            deadline=time.monotonic() + self.settings.llm_timeout_seconds,
        )

    def complete_bounded(self, payload, *, token_limit, deadline, cancelled=None, observer=None):
        control = _CompletionControl(token_limit, deadline, cancelled, observer)
        request, metadata = self._preflight(payload, control)
        key = os.environ.get(self.settings.llm_api_key_env)
        if type(key) is not str or not 1 <= len(key) <= 4096:
            raise GatewayError("LLM_CONFIGURATION_REQUIRED")
        timeout = min(self.settings.llm_timeout_seconds, max(0.001, control.remaining()))
        client = self._client_factory(key, timeout)
        started = time.monotonic()
        if control.observer is not None:
            control.observer(True)
        try:
            message = client.messages.create(**request)
        except GatewayError:
            raise
        except Exception as exc:
            raise GatewayError(_status_code(exc)) from None
        finally:
            if control.observer is not None:
                control.observer(False)
        metadata["generation_ms"] = round((time.monotonic() - started) * 1000)
        response = self._compatible(message)
        return response, completion_metadata(response, metadata)

    @staticmethod
    def _compatible(message):
        """The SDK message as the compatible gateway's response dict."""
        try:
            text = "".join(b.text for b in message.content if getattr(b, "type", None) == "text")
            usage = message.usage
            prompt = (
                usage.input_tokens
                + (getattr(usage, "cache_read_input_tokens", None) or 0)
                + (getattr(usage, "cache_creation_input_tokens", None) or 0)
            )
            completion = usage.output_tokens
            finish = FINISH.get(message.stop_reason, str(message.stop_reason))
            model = str(message.model)
        except Exception:
            raise GatewayError("LLM_RESPONSE_INVALID") from None
        return dict(
            model=model,
            choices=[
                dict(index=0, message=dict(role="assistant", content=text), finish_reason=finish)
            ],
            usage=dict(
                prompt_tokens=prompt,
                completion_tokens=completion,
                total_tokens=prompt + completion,
            ),
        )
