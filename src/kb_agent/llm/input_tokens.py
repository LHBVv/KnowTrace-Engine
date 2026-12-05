"""Offline input counts for an explicit, narrowly supported prompt profile.

The default keeps the compatible gateway's UTF-8 reservation. The optional
profile counts a pinned V4.1 text template and adds a fixed margin; it does not
prove the token count of an arbitrary server or a future model-alias update.
"""

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from kb_agent.llm.gateway import _encode

ASSET_PATH = Path(__file__).parent / "assets" / "deepseek_v41_1017" / "tokenizer.json"
MAX_TOKENIZER_BYTES = 8 * 1024 * 1024
ASSET_SHA256 = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"
PROFILE_SOURCE = "profile_tokenizer_with_margin"
_CONTROL_TOKENS = (
    "<｜begin▁of▁sentence｜>",
    "<｜System｜>",
    "<｜User｜>",
    "<｜Assistant｜>",
    "</think>",
)
_JSON_FORMAT = (
    "\n\n## Response Format:\n\n"
    "You MUST strictly adhere to the following schema to reply:\n"
    '{"type": "json_object"}'
)
# Native tool definitions (#40) are counted as compact JSON plus a reservation for the
# server's tool template, which that count misses. Public live calibration on 2026-11-01
# (deepseek-flash, thinking off, 19 planner requests): the template added 231 tokens with
# finish alone, 252 with 2 tools, 325 with 5 and 333 with 6, whatever the message length.
TOOLS_TEMPLATE_BASE = 256
TOOLS_TEMPLATE_EACH = 32


def _utf8_count(request):
    return (
        len(_encode(request))
        + 64
        + 32 * len(request["messages"])
        + 64 * len(request.get("tools", []))
    )


def _supports_profile(request, settings):
    if getattr(settings, "llm_input_counter", "utf8_upper_bound") != "deepseek_v41_1017":
        return False
    try:
        base_url = settings.llm_base_url
        if type(base_url) is not str or any(ord(c) <= 32 or ord(c) >= 127 for c in base_url):
            return False
        endpoint = urlsplit(base_url)
        if (
            endpoint.scheme != "https"
            or endpoint.hostname != "api.deepseek.com"
            or endpoint.port not in {None, 443}
            or endpoint.path not in {"", "/", "/v1", "/v1/"}
            or endpoint.username is not None
            or endpoint.password is not None
            or endpoint.query
            or endpoint.fragment
            or "\\" in base_url
        ):
            return False
    except (AttributeError, TypeError, ValueError):
        return False
    messages = request.get("messages")
    native = "tools" in request
    return (
        not request.keys()
        - {
            "model",
            "messages",
            "max_tokens",
            "max_completion_tokens",
            "temperature",
            "seed",
            "thinking",
            *(("tools", "tool_choice", "parallel_tool_calls") if native else ("response_format",)),
        }
        and getattr(settings, "model_alias", None) == request.get("model") == "deepseek-flash"
        and request.get("thinking") == {"type": "disabled"}
        and (native or request.get("response_format") == {"type": "json_object"})
        and type(messages) is list
        and len(messages) == 2
        and all(
            type(message) is dict
            and set(message) == {"role", "content"}
            and message["role"] == role
            and type(message["content"]) is str
            and bool(message["content"].strip())
            for message, role in zip(messages, ("system", "user"), strict=True)
        )
    )


@lru_cache(maxsize=1)
def _load_tokenizer():
    """Load only verified package bytes; no Hub lookup, cache search or download."""
    try:
        if any(
            path.is_symlink() or path.is_junction() for path in (ASSET_PATH, *ASSET_PATH.parents)
        ):
            return None
        if not ASSET_PATH.is_file() or ASSET_PATH.stat().st_size > MAX_TOKENIZER_BYTES:
            return None
        with ASSET_PATH.open("rb") as source:
            raw = source.read(MAX_TOKENIZER_BYTES + 1)
        if len(raw) > MAX_TOKENIZER_BYTES or hashlib.sha256(raw).hexdigest() != ASSET_SHA256:
            return None
        from tokenizers import Tokenizer

        specification = json.loads(raw)
        vocabulary = {token["content"]: token["id"] for token in specification["added_tokens"]}
        if any(token not in vocabulary for token in _CONTROL_TOKENS):
            return None
        # Several control spellings are marked special=false in this tokenizer.
        # Remove all added vocabulary so text typed by a user stays plain text.
        specification["added_tokens"] = []
        tokenizer = Tokenizer.from_str(json.dumps(specification, ensure_ascii=False))
        tokenizer.no_truncation()
        tokenizer.no_padding()
        return tokenizer
    except Exception:
        # This optional capability must fail conservatively, including when its
        # native runtime is unavailable. Never expose local paths or raw errors.
        return None


def _profile_tokens(request):
    tokenizer = _load_tokenizer()
    if tokenizer is None:
        return None
    try:
        # The JSON-mode template suffix joins the system content into one plain
        # region. Only the five control tokens inserted by our template count as
        # control tokens; control-like spellings inside either message do not.
        tools = request.get("tools")
        system = request["messages"][0]["content"] + ("" if tools else _JSON_FORMAT)
        user = request["messages"][1]["content"]
        texts = [system, user]
        reserved = 0
        if tools:
            texts.append(json.dumps(tools, ensure_ascii=False, separators=(",", ":")))
            reserved = TOOLS_TEMPLATE_BASE + TOOLS_TEMPLATE_EACH * len(tools)
        return (
            len(_CONTROL_TOKENS)
            + reserved
            + sum(len(tokenizer.encode(text, add_special_tokens=False).ids) for text in texts)
        )
    except Exception:
        return None


def count_input_tokens(request, settings, *, profile_disabled=False):
    """Count the final wire request, falling back on every unsupported path."""
    if not profile_disabled and _supports_profile(request, settings):
        measured = _profile_tokens(request)
        if measured is not None:
            # ceil(raw * 1.10) + 128, without floating-point rounding.
            return (measured * 11 + 9) // 10 + 128, PROFILE_SOURCE
    return _utf8_count(request), "utf8_upper_bound"


def count_text_tokens(text, settings):
    """One text's tokens for a local budget (#42 history), with the same counter choice.

    With the DeepSeek profile selected the pinned tokenizer counts the text (no margin: a
    budget, not a send check); otherwise its UTF-8 bytes, the gateway's upper bound.
    """
    if getattr(settings, "llm_input_counter", "utf8_upper_bound") == "deepseek_v41_1017":
        tokenizer = _load_tokenizer()
        if tokenizer is not None:
            try:
                return len(tokenizer.encode(text, add_special_tokens=False).ids), PROFILE_SOURCE
            except Exception:
                pass
    return len(text.encode("utf-8")), "utf8_upper_bound"
