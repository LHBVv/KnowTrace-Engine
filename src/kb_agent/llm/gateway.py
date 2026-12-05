"""Shared model-call errors, JSON bounds and completion deadlines."""

import json
import math
import time

from kb_agent.grounding.qa_common import QAError

MAX_JSON_BYTES = 512 * 1024
ERROR_CODES = (
    "LLM_REQUEST_INVALID",
    "LLM_REQUEST_TOO_LARGE",
    "LLM_CONNECTION_FAILED",
    "LLM_TIMEOUT",
    "LLM_NOT_READY",
    "LLM_HTTP_ERROR",
    "LLM_RESPONSE_TOO_LARGE",
    "LLM_RESPONSE_INVALID",
    "LLM_CONTEXT_EXCEEDED",
    "LLM_TOKEN_BUDGET_EXCEEDED",
    "LLM_CANCELLED",
    "LLM_CONFIGURATION_REQUIRED",
    "LLM_AUTH_FAILED",
    "LLM_RATE_LIMITED",
    "LLM_TOOL_UNSUPPORTED",
)


class GatewayError(QAError):
    """A controlled code, never the server body, prompt or original exception."""

    def __init__(self, code: str):
        if code not in ERROR_CODES:
            raise ValueError("Invalid gateway error code")
        self.code = code
        super().__init__(f"模型调用失败（{code}）")


def _encode(payload: dict) -> bytes:
    if type(payload) is not dict:
        raise GatewayError("LLM_REQUEST_INVALID")
    try:
        raw = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, UnicodeError, RecursionError):
        raise GatewayError("LLM_REQUEST_INVALID") from None
    if len(raw) > MAX_JSON_BYTES:
        raise GatewayError("LLM_REQUEST_TOO_LARGE")
    return raw


def _reject_constant(value):
    raise ValueError("Non-finite JSON number")


class _CompletionControl:
    def __init__(self, token_limit, deadline, cancelled, observer=None):
        try:
            finite_deadline = type(deadline) in (int, float) and math.isfinite(deadline)
        except OverflowError:
            finite_deadline = False
        if (
            type(token_limit) is not int
            or not 1 <= token_limit <= 256 * 1024
            or not finite_deadline
            or cancelled is not None
            and not callable(cancelled)
        ):
            raise GatewayError("LLM_REQUEST_INVALID")
        self.token_limit, self.deadline = token_limit, deadline
        self.cancelled = cancelled or (lambda: False)
        self.observer = observer

    def check(self):
        try:
            stopped = self.cancelled()
            if type(stopped) is not bool or stopped:
                raise ValueError
        except Exception:
            raise GatewayError("LLM_CANCELLED") from None
        if time.monotonic() >= self.deadline:
            raise GatewayError("LLM_TIMEOUT")

    def remaining(self):
        self.check()
        return self.deadline - time.monotonic()
