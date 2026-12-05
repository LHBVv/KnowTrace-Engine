"""Explicit counter selection and attributable accounting stay compatible."""

import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.config import LocalSettings, load_settings
from kb_agent.llm.usage import accounted_tokens, accounting_fields, completion_metadata


def metadata():
    return dict(
        input_tokens=200,
        input_tokens_source="profile_tokenizer_with_margin",
        output_budget=64,
        context_tokens=4096,
        preflight_ms=0,
    )


def test_counter_default_remains_conservative_and_profile_requires_explicit_selection():
    assert LocalSettings().llm_input_counter == "utf8_upper_bound"
    assert LocalSettings(llm_input_counter="deepseek_v41_1017").llm_input_counter == (
        "deepseek_v41_1017"
    )


@pytest.mark.parametrize("value", [None, True, 1, "", "deepseek", "DEEPSEEK_V41_1017"])
def test_unknown_counter_setting_is_rejected(value):
    with pytest.raises(ValidationError):
        LocalSettings(llm_input_counter=value)


def test_counter_selection_can_be_loaded_from_an_explicit_synthetic_config(tmp_path):
    path = tmp_path / "synthetic-settings.toml"
    path.write_text('llm_input_counter = "deepseek_v41_1017"\n', encoding="utf-8")
    assert load_settings(path).llm_input_counter == "deepseek_v41_1017"


def test_profile_estimate_source_is_preserved_with_actual_provider_usage():
    result = completion_metadata(
        dict(usage=dict(prompt_tokens=100, completion_tokens=5, total_tokens=105)), metadata()
    )
    assert result["input_tokens_source"] == "profile_tokenizer_with_margin"
    assert result["usage_source"] == "provider"
    assert result["usage_prompt_tokens"] == 100
    assert accounted_tokens(result) == 105
    assert accounting_fields(result)["input_tokens_source"] == "profile_tokenizer_with_margin"


def test_profile_reservation_is_fully_charged_when_provider_usage_is_absent():
    result = completion_metadata({}, metadata())
    assert result["input_tokens_source"] == "profile_tokenizer_with_margin"
    assert result["usage_source"] == "conservative_estimate"
    assert result["usage_prompt_tokens"] == 200
    assert result["usage_completion_tokens"] == 64
    assert accounted_tokens(result) == 264


@pytest.mark.parametrize("source", ["profile_tokenizer", "tokenizer", "provider", "guess"])
def test_similar_unapproved_source_names_cannot_be_forged(source):
    measured = metadata()
    measured["input_tokens_source"] = source
    with pytest.raises(ValueError):
        completion_metadata({}, measured)
    valid = completion_metadata({}, metadata())
    valid["input_tokens_source"] = source
    with pytest.raises(ValueError):
        accounting_fields(valid)
