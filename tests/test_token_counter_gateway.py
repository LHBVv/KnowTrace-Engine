"""Model admission and usage use the same fixed-profile request count."""

import json
import sys
import time
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.llm import input_tokens
from kb_agent.llm import openai_compatible as cloud
from kb_agent.llm.gateway import GatewayError
from kb_agent.llm.structured_output import schema_response_format


def settings(**changes):
    return SimpleNamespace(
        **{
            "model_alias": "deepseek-flash",
            "context_tokens": 32_768,
            "max_output_tokens": 128,
            "llm_timeout_seconds": 10,
            "llm_base_url": "https://api.deepseek.com/v1",
            "llm_api_key_env": "KNOWTRACE_LLM_API_KEY",
            "llm_auth": "env",
            "llm_send_seed": False,
            "llm_max_tokens_field": "max_tokens",
            "llm_response_format": "json_object",
            "llm_thinking": "disabled",
            "llm_input_counter": "deepseek_v41_1017",
            **changes,
        }
    )


def payload(*, schema=None, user="自编中文问题：年报收入是多少？"):
    return {
        "model": "deepseek-flash",
        "messages": [
            {"role": "system", "content": "只返回 JSON。"},
            {"role": "user", "content": user},
        ],
        "max_tokens": 64,
        "temperature": 0,
        "response_format": schema_response_format(schema or {"type": "object"}, "synthetic"),
    }


def reply(prompt=10, completion=2):
    return dict(
        choices=[dict(finish_reason="stop", message=dict(content="{}"))],
        usage=dict(
            prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion
        ),
    )


def measure(gateway, value, *, limit=32_768):
    return gateway.measure_bounded(value, token_limit=limit, deadline=time.monotonic() + 10)


def complete(gateway, value, *, limit=32_768):
    return gateway.complete_bounded(value, token_limit=limit, deadline=time.monotonic() + 10)


def test_preflight_counts_the_final_schema_instruction_and_sends_that_exact_request():
    config = settings()
    gateway = cloud.OpenAICompatibleGateway(config)
    value = payload(
        schema={
            "type": "object",
            "properties": {"出处": {"type": "string", "description": "自编约束。" * 100}},
            "required": ["出处"],
        }
    )
    original = deepcopy(value)
    before = measure(gateway, value)
    with patch.object(
        cloud.OpenAICompatibleTransport, "request_json", return_value=reply()
    ) as post:
        _, after = complete(gateway, value)
    sent = post.call_args.args[0]
    assert value == original
    assert sent["response_format"] == {"type": "json_object"}
    assert sent["thinking"] == {"type": "disabled"}
    contract = sent["messages"][0]["content"]
    assert "JSON Schema:\n" in contract and "自编约束。" * 100 in contract
    assert len(sent["messages"]) == 2
    expected, source = input_tokens.count_input_tokens(sent, config)
    assert source == "profile_tokenizer_with_margin"
    assert before["input_tokens"] == after["input_tokens"] == expected
    assert before["input_tokens_source"] == after["input_tokens_source"] == source
    assert before["input_tokens"] > measure(gateway, payload())["input_tokens"]
    post.assert_called_once()


@pytest.mark.parametrize("kind", ["allowance", "context"])
def test_exact_total_budget_is_admitted_and_one_less_never_posts(kind):
    value = payload()
    initial = measure(cloud.OpenAICompatibleGateway(settings()), value)
    total = initial["input_tokens"] + initial["output_budget"]
    exact = cloud.OpenAICompatibleGateway(
        settings(context_tokens=total if kind == "context" else 32_768)
    )
    with patch.object(
        cloud.OpenAICompatibleTransport, "request_json", return_value=reply()
    ) as post:
        _, metadata = complete(exact, value, limit=total if kind == "allowance" else 32_768)
    assert metadata["input_tokens"] + metadata["output_budget"] == total
    post.assert_called_once()
    smaller = cloud.OpenAICompatibleGateway(
        settings(context_tokens=total - 1 if kind == "context" else 32_768)
    )
    expected = "LLM_CONTEXT_EXCEEDED" if kind == "context" else "LLM_TOKEN_BUDGET_EXCEEDED"
    with (
        patch.object(cloud.OpenAICompatibleTransport, "request_json") as rejected_post,
        patch.object(cloud, "HTTPSConnection") as connection,
        pytest.raises(GatewayError) as caught,
    ):
        complete(smaller, value, limit=total - 1 if kind == "allowance" else 32_768)
    assert caught.value.code == expected
    rejected_post.assert_not_called()
    connection.assert_not_called()


@pytest.mark.parametrize("usage", [None, {}, {"prompt_tokens": 1, "completion_tokens": 1}])
def test_missing_or_invalid_usage_keeps_the_entire_profile_reservation(usage):
    value = payload()
    gateway = cloud.OpenAICompatibleGateway(settings())
    answer = reply()
    answer["usage"] = usage
    with patch.object(cloud.OpenAICompatibleTransport, "request_json", return_value=answer) as post:
        _, metadata = complete(gateway, value)
    assert metadata["input_tokens_source"] == "profile_tokenizer_with_margin"
    assert metadata["usage_source"] == "conservative_estimate"
    assert metadata["usage_prompt_tokens"] == metadata["input_tokens"]
    assert metadata["usage_completion_tokens"] == value["max_tokens"]
    assert metadata["accounted_tokens"] == metadata["input_tokens"] + value["max_tokens"]
    post.assert_called_once()


def test_small_actual_usage_never_reduces_future_admission_counts():
    value = payload(user="自编中文问题。" * 100)
    gateway = cloud.OpenAICompatibleGateway(settings())
    before = measure(gateway, value)
    with patch.object(cloud.OpenAICompatibleTransport, "request_json", return_value=reply(1, 0)):
        _, metadata = complete(gateway, value)
    after = measure(gateway, value)
    assert metadata["accounted_tokens"] == 1
    assert metadata["usage_source"] == "provider"
    assert after["input_tokens"] == before["input_tokens"]
    assert after["input_tokens_source"] == "profile_tokenizer_with_margin"


def test_valid_provider_overage_disables_only_this_gateway_profile_without_retry():
    value = payload()
    config = settings()
    gateway = cloud.OpenAICompatibleGateway(config)
    before = measure(gateway, value)
    actual = before["input_tokens"] + 1
    with patch.object(
        cloud.OpenAICompatibleTransport, "request_json", return_value=reply(actual, 2)
    ) as post:
        _, metadata = complete(gateway, value)
    post.assert_called_once()
    assert metadata["input_tokens"] == before["input_tokens"]
    assert metadata["accounted_tokens"] == actual + 2
    after = measure(gateway, value)
    assert after["input_tokens_source"] == "utf8_upper_bound"
    assert after["input_tokens"] > before["input_tokens"]
    with patch.object(
        cloud.OpenAICompatibleTransport, "request_json", return_value=reply()
    ) as post:
        _, next_metadata = complete(gateway, value)
    assert next_metadata["input_tokens_source"] == "utf8_upper_bound"
    assert next_metadata["input_tokens"] == after["input_tokens"]
    post.assert_called_once()
    assert config.llm_input_counter == "deepseek_v41_1017"
    independent = measure(cloud.OpenAICompatibleGateway(config), value)
    assert independent["input_tokens_source"] == "profile_tokenizer_with_margin"
    assert independent["input_tokens"] == before["input_tokens"]


def test_malformed_overage_does_not_disable_profile_or_create_another_request():
    value = payload()
    gateway = cloud.OpenAICompatibleGateway(settings())
    before = measure(gateway, value)
    bad = reply(before["input_tokens"] + 100, 2)
    bad["usage"]["total_tokens"] += 1
    with patch.object(cloud.OpenAICompatibleTransport, "request_json", return_value=bad) as post:
        _, metadata = complete(gateway, value)
    assert metadata["usage_source"] == "conservative_estimate"
    assert metadata["accounted_tokens"] == before["input_tokens"] + value["max_tokens"]
    assert measure(gateway, value)["input_tokens_source"] == "profile_tokenizer_with_margin"
    post.assert_called_once()


def test_profile_disabled_measure_and_send_both_keep_the_original_byte_algorithm():
    value = payload()
    config = settings(llm_input_counter="utf8_upper_bound")
    gateway = cloud.OpenAICompatibleGateway(config)
    before = measure(gateway, value)
    with patch.object(
        cloud.OpenAICompatibleTransport, "request_json", return_value=reply()
    ) as post:
        _, after = complete(gateway, value)
    sent = post.call_args.args[0]
    expected = len(json.dumps(sent, ensure_ascii=False, allow_nan=False).encode("utf-8")) + 128
    assert before["input_tokens_source"] == after["input_tokens_source"] == "utf8_upper_bound"
    assert before["input_tokens"] == after["input_tokens"] == expected
