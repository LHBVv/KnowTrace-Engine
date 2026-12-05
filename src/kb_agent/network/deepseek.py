"""DeepSeek search transport, bounded response parsing and safe diagnostics."""

import json
import re
from urllib.parse import urlsplit

from kb_agent.network.control import WebError
from kb_agent.network.files import strict_json
from kb_agent.network.http import MAX_SEARCH_BYTES, HttpsTransport, checked_url
from kb_agent.network.leads import bounded_clues
from kb_agent.network.policy import NetworkPolicy

ENDPOINT = "https://api.deepseek.com/anthropic/v1/messages"
MODEL = "deepseek-flash"
MAX_TOKENS = 1024
MAX_USES = 5
MAX_RESULTS_PER_USE = 50
MAX_BLOCKED_SOURCE_BYTES = 4096
SEARCH_INSTRUCTIONS = (
    "请给出最多6个简短要点，每点只写一个可核实陈述、最多120字，保留必要条件和来源链接。"
    "不写长篇综述，不把搜索摘要自称为已经核实的证据。"
)


class DeepSeekTransport(HttpsTransport):
    # No caller-controlled endpoint, headers, credential destination or redirects.
    POST_URL = ENDPOINT

    def post_headers(self, credential):
        return {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "x-api-key": credential,
            "anthropic-version": "2023-06-01",
        }


class SearchControl:
    """Use the existing cancellation and policy guard with the search read window."""

    def __init__(self, control):
        self._control = control

    @property
    def clock(self):
        return self._control.clock

    @property
    def deadline(self):
        return self._control.deadline

    def check(self):
        self._control.check()

    def timeout(self):
        self.check()
        # A generated search can wait longer than the regular page's 5-second read.
        # The original absolute deadline and cancellation guard stay authoritative.
        return max(0.001, self._control.deadline - self._control.clock())


def request_body(query):
    policy = NetworkPolicy(enabled=True)
    checked, _ = policy.check([query], policy.allowed_domains, "local_first")
    if checked != (query,):
        raise WebError("WEB_REQUEST_INVALID")
    return {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "stream": False,
        "system": SEARCH_INSTRUCTIONS,
        "messages": [{"role": "user", "content": [{"type": "text", "text": query}]}],
        "tools": [{"type": "web_search_20250305", "name": "web_search", "max_uses": MAX_USES}],
    }


def public_source_url(url):
    """Validate a source URL's syntax without granting permission to fetch it."""
    host = urlsplit(url).hostname
    if not host:
        raise WebError("WEB_URL_DENIED")
    return checked_url(url, (host,)).url


def _label(value):
    if value is None:
        return None
    if type(value) is not str or not re.fullmatch(r"[A-Za-z0-9_.:/-]{1,128}", value):
        raise ValueError
    return value


def _usage(value, *, enforce_limit=True):
    if value is None:
        return None  # Unavailable is not zero cost.
    if type(value) is not dict:
        raise ValueError
    result = {}
    for key in (
        "input_tokens",
        "output_tokens",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
    ):
        if key in value:
            count = value[key]
            if type(count) is not int or not 0 <= count <= 10**9:
                raise ValueError
            result[key] = count
    tool = value.get("server_tool_use")
    if tool is not None:
        if type(tool) is not dict:
            raise ValueError
        if "web_search_requests" in tool:
            count = tool["web_search_requests"]
            maximum = MAX_USES if enforce_limit else 10**9
            if type(count) is not int or not 0 <= count <= maximum:
                raise ValueError
            result["server_tool_use"] = {"web_search_requests": count}
    return result or None


def validate_usage(value, *, enforce_limit=True):
    """Strict canonical counters at internal boundaries, never arbitrary metadata."""
    result = _usage(value, enforce_limit=enforce_limit)
    if result != value:
        raise ValueError("Invalid usage counters")
    return result


SEARCH_RESPONSE_ERRORS = frozenset(
    {
        "WEB_CREDENTIAL_REJECTED",
        "WEB_SERVICE_LIMIT",
        "WEB_SEARCH_FAILED",
        "WEB_SEARCH_INVALID",
        "WEB_SEARCH_NO_SOURCES",
        "WEB_SEARCH_TOOL_FAILED",
    }
)
DIAGNOSTIC_STAGES = frozenset(
    {
        "http_status",
        "body",
        "json",
        "envelope",
        "content",
        "block",
        "search_limit",
        "tool_result",
        "tool_error",
        "result_row",
        "source_fields",
        "no_sources",
        "model",
        "stop_reason",
        "usage",
        "clue_fields",
    }
)
TOOL_ERROR_CODES = frozenset(
    {
        "too_many_requests",
        "invalid_tool_input",
        "max_uses_exceeded",
        "query_too_long",
        "request_too_large",
        "unavailable",
        "unknown",
    }
)


def validate_diagnostics(value):
    """Only fixed labels and bounded counters can cross the failure boundary."""
    try:
        if type(value) is not dict or set(value) != {
            "http_status",
            "response_bytes",
            "failure_stage",
            "tool_error_code",
            "usage_state",
            "usage",
        }:
            raise ValueError
        if type(value["http_status"]) is not int or not 100 <= value["http_status"] <= 599:
            raise ValueError
        if type(value["response_bytes"]) is not int or not 0 <= value["response_bytes"] <= 2**31:
            raise ValueError
        if (
            type(value["failure_stage"]) is not str
            or value["failure_stage"] not in DIAGNOSTIC_STAGES
        ):
            raise ValueError
        if value["tool_error_code"] is not None and (
            type(value["tool_error_code"]) is not str
            or value["tool_error_code"] not in TOOL_ERROR_CODES
        ):
            raise ValueError
        if type(value["usage_state"]) is not str or value["usage_state"] not in {
            "unknown",
            "reported",
            "invalid",
        }:
            raise ValueError
        usage = value["usage"]
        if _usage(usage, enforce_limit=False) != usage:
            raise ValueError
        if (value["usage_state"] == "reported") != (usage is not None):
            raise ValueError
        return value
    except (ValueError, TypeError, KeyError):
        raise WebError("WEB_WORKER_FAILED") from None


class SearchResponseError(WebError):
    def __init__(self, code, diagnostics):
        if type(code) is not str or code not in SEARCH_RESPONSE_ERRORS:
            raise WebError("WEB_WORKER_FAILED")
        super().__init__(code)
        self.diagnostics = validate_diagnostics(diagnostics)


def parse_search(response, allowed, *, retain_clues=False):
    diagnostics = dict(
        http_status=response.status,
        response_bytes=len(response.body),
        failure_stage="http_status",
        tool_error_code=None,
        usage_state="unknown",
        usage=None,
    )
    try:
        return _parse_search(response, allowed, diagnostics, retain_clues=retain_clues)
    except (ValueError, TypeError, KeyError, UnicodeError, RecursionError) as exc:
        code = exc.code if isinstance(exc, WebError) else "WEB_SEARCH_INVALID"
        raise SearchResponseError(code, diagnostics) from None


def _parse_search(response, allowed, diagnostics, *, retain_clues=False):
    if response.status in (401, 403):
        raise WebError("WEB_CREDENTIAL_REJECTED")
    if response.status in (402, 429):
        raise WebError("WEB_SERVICE_LIMIT")
    if response.status != 200:
        raise WebError("WEB_SEARCH_FAILED")
    diagnostics["failure_stage"] = "body"
    if (
        len(response.body) > MAX_SEARCH_BYTES
        or response.headers.get("content-encoding", "identity").lower() != "identity"
    ):
        raise ValueError
    diagnostics["failure_stage"] = "json"
    value = strict_json(response.body.decode("utf-8"))
    diagnostics["failure_stage"] = "envelope"
    if type(value) is not dict or "error" in value:
        raise ValueError
    try:
        diagnostics["usage"] = _usage(value.get("usage"), enforce_limit=False)
        diagnostics["usage_state"] = "reported" if diagnostics["usage"] is not None else "unknown"
    except (ValueError, TypeError):
        diagnostics["usage_state"] = "invalid"
    diagnostics["failure_stage"] = "content"
    blocks = value.get("content")
    if type(blocks) is not list or len(blocks) > 64:
        raise ValueError
    found, seen, native, count, summary = [], set(), 0, 0, False
    blocked, blocked_seen, blocked_bytes = [], set(), 0
    texts = []
    for block in blocks:
        diagnostics["failure_stage"] = "block"
        if type(block) is not dict:
            raise ValueError
        if block.get("type") == "text":
            summary |= bool(block.get("text"))
            if retain_clues:
                texts.append(block.get("text"))
        if block.get("type") != "web_search_tool_result":
            continue
        native += 1
        rows = block.get("content")
        # A native tool error is a valid failure shape, never search evidence.
        if type(rows) is dict and rows.get("type") == "web_search_tool_result_error":
            diagnostics["failure_stage"] = "tool_error"
            code = rows.get("error_code")
            diagnostics["tool_error_code"] = (
                code if type(code) is str and code in TOOL_ERROR_CODES else "unknown"
            )
            raise WebError("WEB_SEARCH_TOOL_FAILED")
        diagnostics["failure_stage"] = "search_limit"
        if native > MAX_USES:
            raise ValueError
        diagnostics["failure_stage"] = "tool_result"
        if type(rows) is not list or len(rows) > MAX_RESULTS_PER_USE:
            raise ValueError
        for row in rows:
            diagnostics["failure_stage"] = "result_row"
            if type(row) is not dict or row.get("type") != "web_search_result":
                raise ValueError
            url, title = row.get("url"), row.get("title", "")
            diagnostics["failure_stage"] = "source_fields"
            if (
                type(url) is not str
                or not 0 < len(url) <= 4096
                or type(title) is not str
                or len(title) > 1024
            ):
                raise ValueError
            count += 1
            try:
                canonical = checked_url(url, allowed).url
            except WebError:
                try:
                    canonical = public_source_url(url)
                except (WebError, ValueError):
                    continue
                item = dict(title=title, url=canonical)
                size = len(json.dumps(item, ensure_ascii=False).encode("utf-8"))
                if (
                    canonical not in blocked_seen
                    and len(blocked) < 5
                    and blocked_bytes + size <= MAX_BLOCKED_SOURCE_BYTES
                ):
                    blocked.append(item)
                    blocked_seen.add(canonical)
                    blocked_bytes += size
                continue
            if canonical not in seen and len(found) < 5:
                found.append({"title": title, "url": canonical})
                seen.add(canonical)
    diagnostics["failure_stage"] = "no_sources"
    if not native or not count:
        raise WebError("WEB_SEARCH_NO_SOURCES")
    diagnostics["failure_stage"] = "model"
    model = _label(value.get("model"))
    diagnostics["failure_stage"] = "stop_reason"
    stop_reason = _label(value.get("stop_reason"))
    diagnostics["failure_stage"] = "usage"
    usage = _usage(value.get("usage"))
    result = dict(
        model=model,
        stop_reason=stop_reason,
        usage=usage,
        sources=found,
        source_count=count,
        unverified_summary_present=summary,
    )
    if retain_clues:
        diagnostics["failure_stage"] = "clue_fields"
        result["clues"], result["clue_diagnostics"] = bounded_clues(texts)
        result["blocked_sources"] = blocked
    return result
