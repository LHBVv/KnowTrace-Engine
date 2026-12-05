"""Request-local token accounting for OpenAI-compatible completion responses.

Preflight counts bound admission; provider usage accounts completed calls. Missing
or malformed usage retains the full input-plus-output allowance, never zero.
"""

from typing import Any, TypeGuard

BASE_FIELDS = frozenset(
    {"input_tokens", "output_budget", "context_tokens", "preflight_ms", "generation_ms"}
)
ACCOUNTING_FIELDS = frozenset(
    {
        "input_tokens_source",
        "usage_source",
        "usage_prompt_tokens",
        "usage_completion_tokens",
        "usage_total_tokens",
        "accounted_tokens",
    }
)
INPUT_SOURCES = frozenset({"server_tokenizer", "utf8_upper_bound", "profile_tokenizer_with_margin"})


def _preflight(metadata):
    if type(metadata) is not dict or any(
        type(metadata.get(key)) is not int or metadata[key] < 1
        for key in ("input_tokens", "output_budget")
    ):
        raise ValueError("Invalid completion accounting")
    return metadata["input_tokens"] + metadata["output_budget"]


def _counts(value, keys) -> TypeGuard[dict]:
    return type(value) is dict and all(
        type(value.get(key)) is int and value[key] >= 0 for key in keys
    )


def completion_metadata(response, metadata) -> dict[str, Any]:
    """Return safe, explicit usage fields without forwarding arbitrary provider data.

    An invalid or absent provider usage object is an estimate of the *maximum*
    configured completion, including for truncated and otherwise unusable replies.
    Input measurement and provider usage remain separate, attributable quantities.
    """
    total = _preflight(metadata)
    source = metadata.get("input_tokens_source", "server_tokenizer")
    if type(source) is not str or source not in INPUT_SOURCES:
        raise ValueError("Invalid completion accounting")
    value = {key: metadata[key] for key in BASE_FIELDS if key in metadata}
    usage = response.get("usage") if type(response) is dict else None
    keys = ("prompt_tokens", "completion_tokens", "total_tokens")
    if _counts(usage, keys) and usage["total_tokens"] == (
        usage["prompt_tokens"] + usage["completion_tokens"]
    ):
        reported = True
        prompt, completion = usage["prompt_tokens"], usage["completion_tokens"]
        accounted = usage["total_tokens"]
    else:
        reported = False
        prompt, completion = metadata["input_tokens"], metadata["output_budget"]
        accounted = total
    value.update(
        input_tokens_source=source,
        usage_source="provider" if reported else "conservative_estimate",
        usage_prompt_tokens=prompt,
        usage_completion_tokens=completion,
        usage_total_tokens=accounted,
        accounted_tokens=accounted,
    )
    return value


def accounting_fields(metadata):
    """Validate all new fields together; old injected gateways keep their contract."""
    estimate = _preflight(metadata)
    present = ACCOUNTING_FIELDS.intersection(metadata)
    if not present:
        return {}
    if present != ACCOUNTING_FIELDS:
        raise ValueError("Invalid completion accounting")
    if (
        type(metadata["input_tokens_source"]) is not str
        or metadata["input_tokens_source"] not in INPUT_SOURCES
        or type(metadata["usage_source"]) is not str
        or metadata["usage_source"] not in {"provider", "conservative_estimate"}
        or not _counts(
            metadata,
            (
                "usage_prompt_tokens",
                "usage_completion_tokens",
                "usage_total_tokens",
                "accounted_tokens",
            ),
        )
        or metadata["usage_total_tokens"]
        != metadata["usage_prompt_tokens"] + metadata["usage_completion_tokens"]
        or metadata["accounted_tokens"] != metadata["usage_total_tokens"]
        or metadata["usage_source"] == "conservative_estimate"
        and (
            metadata["usage_prompt_tokens"] != metadata["input_tokens"]
            or metadata["usage_completion_tokens"] != metadata["output_budget"]
            or metadata["accounted_tokens"] != estimate
        )
    ):
        raise ValueError("Invalid completion accounting")
    return {key: metadata[key] for key in ACCOUNTING_FIELDS}


def accounted_tokens(metadata):
    """Legacy replies cost their reservation; new replies use validated accounting."""
    return accounting_fields(metadata).get("accounted_tokens", _preflight(metadata))
