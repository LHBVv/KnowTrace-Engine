"""OpenAI reasoning models as a #57 judge: two opt-in request options, defaults unchanged.

Only fake transports and synthetic settings; no key is read and nothing is sent.
"""

import json
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_openai_compatible import assert_code, payload, settings

from kb_agent.config import ConfigError, LocalSettings, load_settings, settings_text
from kb_agent.evaluation import quality_review as review
from kb_agent.evaluation.recording import usage
from kb_agent.llm import openai_compatible as cloud
from kb_agent.llm.structured_output import schema_response_format

# The judge's own key variable (DEVELOPMENT.md template); only its name, never a value.
JUDGE_KEY_ENV = "KNOWTRACE_JUDGE_API_KEY"
# The DeepSeek judge request as the v1.4 baselines send it (library settings, 10/31).
DEEPSEEK = dict(llm_response_format="json_object", llm_thinking="disabled")
# The OpenAI judge template of DEVELOPMENT.md, without its key and endpoint fields.
OPENAI = dict(
    llm_response_format="json_schema",
    llm_max_tokens_field="max_completion_tokens",
    llm_send_temperature=False,
    llm_reasoning_effort="low",
)
TEMPLATE = """llm_base_url = "https://api.openai.com/v1"
model_alias = "gpt-6.1-terra"
llm_provider_label = "openai"
llm_response_format = "json_schema"
llm_max_tokens_field = "max_completion_tokens"
llm_send_temperature = false
llm_reasoning_effort = "low"
context_tokens = 131072
max_output_tokens = 4096
llm_timeout_seconds = 180
"""


def sent(**changes):
    """The body the transport would POST for the standard synthetic payload."""
    request = payload()
    saved = deepcopy(request)
    with patch.object(
        cloud.OpenAICompatibleTransport, "request_json", return_value={}
    ) as transport:
        cloud.OpenAICompatibleGateway(settings(**changes)).complete(request)
    assert request == saved
    return transport.call_args.args[0]


def test_defaults_send_exactly_what_they_sent_before():
    for base in ({}, DEEPSEEK):
        legacy = sent(**base)  # settings objects without the new fields
        explicit = sent(**base, llm_send_temperature=True, llm_reasoning_effort=None)
        assert legacy == explicit
        assert legacy["temperature"] == 0.2 and "reasoning_effort" not in legacy
    assert sent(**DEEPSEEK)["thinking"] == {"type": "disabled"}
    assert set(sent(**DEEPSEEK)) == {
        "model",
        "messages",
        "max_tokens",
        "temperature",
        "response_format",
        "thinking",
    }


def test_each_option_changes_only_its_own_field():
    base = sent()
    without = sent(llm_send_temperature=False)
    assert "temperature" not in without
    assert without == {k: v for k, v in base.items() if k != "temperature"}
    effort = sent(llm_reasoning_effort="low")
    assert effort == dict(base, reasoning_effort="low")
    for value in sorted(cloud.REASONING_EFFORTS):
        assert sent(llm_reasoning_effort=value)["reasoning_effort"] == value


def test_openai_judge_request_body():
    body = sent(**OPENAI)
    assert set(body) == {
        "model",
        "messages",
        "max_completion_tokens",
        "response_format",
        "reasoning_effort",
    }
    assert body["response_format"] == schema_response_format({"type": "object"}, "synthetic")
    assert body["reasoning_effort"] == "low" and body["max_completion_tokens"] == 64


@pytest.mark.parametrize(
    "changes",
    [
        dict(llm_reasoning_effort="low", llm_thinking="disabled"),
        dict(llm_reasoning_effort="max"),
        dict(llm_reasoning_effort=""),
        dict(llm_reasoning_effort=1),
    ],
)
def test_invalid_effort_never_connects(changes):
    with patch.object(cloud, "HTTPSConnection") as factory:
        assert_code(
            "LLM_CONFIGURATION_REQUIRED",
            lambda: cloud.OpenAICompatibleGateway(settings(**changes)).complete(payload()),
        )
        factory.assert_not_called()


def test_settings_validate_exclusivity_and_round_trip_the_template(tmp_path):
    assert LocalSettings().llm_send_temperature is True
    assert LocalSettings().llm_reasoning_effort is None
    with pytest.raises(ValidationError):
        LocalSettings(llm_thinking="disabled", llm_reasoning_effort="low")
    with pytest.raises(ValidationError):
        LocalSettings(llm_reasoning_effort="max")
    path = tmp_path / "judge.toml"
    path.write_text(TEMPLATE, encoding="utf-8")
    value = load_settings(path)
    assert (value.llm_send_temperature, value.llm_reasoning_effort) == (False, "low")
    assert value.llm_thinking is None
    # The template names its own key variable; only the name is configured, never a value.
    named = LocalSettings(llm_api_key_env=JUDGE_KEY_ENV, llm_reasoning_effort="low")
    assert named.llm_api_key_env == JUDGE_KEY_ENV
    again = tmp_path / "again.toml"
    again.write_text(settings_text(value), encoding="utf-8")
    assert load_settings(again) == value
    bad = tmp_path / "bad.toml"
    bad.write_text(TEMPLATE + 'llm_thinking = "disabled"\n', encoding="utf-8")
    with pytest.raises(ConfigError):
        load_settings(bad)


def test_reasoning_judges_get_room_for_hidden_tokens():
    assert review.review_budget(LocalSettings(max_output_tokens=1024)) == review.REVIEW_TOKENS
    judge = LocalSettings(llm_reasoning_effort="low", max_output_tokens=4096, context_tokens=8192)
    assert review.review_budget(judge) == review.REASONING_REVIEW_TOKENS
    assert review.review_budget(LocalSettings(llm_reasoning_effort="none")) == 256
    small = LocalSettings(llm_reasoning_effort="high", max_output_tokens=512)
    assert review.review_budget(small) == 512
    payloads = []

    def complete(payload, **control):
        payloads.append(payload)
        return dict(
            choices=[
                dict(
                    finish_reason="stop",
                    message=dict(content=json.dumps(dict(verdict="supported", reason="ok"))),
                )
            ],
            usage=dict(
                prompt_tokens=10,
                completion_tokens=40,
                completion_tokens_details=dict(reasoning_tokens=32),
            ),
        ), {}

    unit = dict(kind="assertion", material=dict(type="assertion"))
    fake = SimpleNamespace(complete_bounded=complete)
    review.screen_unit_v2(unit, fake, judge)
    review.screen_unit(unit, fake, judge)
    assert [p["max_tokens"] for p in payloads] == [review.REASONING_REVIEW_TOKENS, 256]


def test_recorded_usage_keeps_reasoning_tokens_apart_when_reported():
    plain = usage(dict(usage=dict(prompt_tokens=10, completion_tokens=5)))
    assert plain == dict(status="reported", input_tokens=10, output_tokens=5)
    reported = usage(
        dict(
            usage=dict(
                prompt_tokens=10,
                completion_tokens=40,
                completion_tokens_details=dict(reasoning_tokens=32),
            )
        )
    )
    assert reported == dict(
        status="reported", input_tokens=10, output_tokens=40, reasoning_tokens=32
    )
    odd = usage(
        dict(
            usage=dict(
                prompt_tokens=10,
                completion_tokens=5,
                completion_tokens_details=dict(reasoning_tokens=9),
            )
        )
    )
    assert "reasoning_tokens" not in odd
