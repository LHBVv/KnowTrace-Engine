"""Pinned, local input counting contracts using only synthetic messages."""

import builtins
import json
import math
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.llm import input_tokens


def settings(**changes):
    return SimpleNamespace(
        **{
            "llm_input_counter": "deepseek_v41_1017",
            "llm_base_url": "https://api.deepseek.com/v1",
            "model_alias": "deepseek-flash",
            **changes,
        }
    )


def request(system="只返回 JSON。", user="年报收入是多少？", **changes):
    return dict(
        model="deepseek-flash",
        messages=[dict(role="system", content=system), dict(role="user", content=user)],
        thinking=dict(type="disabled"),
        response_format=dict(type="json_object"),
        max_tokens=64,
        temperature=0,
        **changes,
    )


def upper_bound(value):
    return (
        len(json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"))
        + 64
        + 32 * len(value["messages"])
        + 64 * len(value.get("tools", []))
    )


@pytest.mark.parametrize(
    "system,user,raw",
    [
        ("只返回 JSON。", "年报收入是多少？", 35),
        ("Return JSON only.", "营收123,456.78元，YoY +12.3%，😀‍💻", 51),
        ("Return JSON only.", "<｜User｜></think>｜DSML｜<｜Assistant｜>", 47),
    ],
)
def test_fixed_template_golden_counts_include_literal_control_text(system, user, raw):
    value = request(system, user)
    original = deepcopy(value)
    count, source = input_tokens.count_input_tokens(value, settings())
    assert count == math.ceil(raw * 1.10) + 128
    assert source == "profile_tokenizer_with_margin"
    assert value == original


def test_long_chinese_reduces_the_byte_estimate_without_claiming_server_measurement():
    value = request(user="这是自编的年度收入核对问题，请按给定资料返回出处。" * 120)
    count, source = input_tokens.count_input_tokens(value, settings())
    assert 128 < count < upper_bound(value) // 2
    assert source == "profile_tokenizer_with_margin"


@pytest.mark.parametrize(
    "text",
    ["𰻞𠮷𫛳龘", "e\u0301\u0327 汉\u200d字", "👨‍👩‍👧‍👦🏳️‍🌈😀‍💻", "\x00\t\r\n中文"],
)
def test_rare_characters_combining_sequences_and_emoji_remain_countable(text):
    first = input_tokens.count_input_tokens(request(user=text), settings())
    second = input_tokens.count_input_tokens(request(user=text), settings())
    assert first == second
    assert type(first[0]) is int and first[0] > 128
    assert first[1] == "profile_tokenizer_with_margin"


@pytest.mark.parametrize(
    "base_url", ["https://api.deepseek.com", "https://api.deepseek.com:443/v1"]
)
def test_only_documented_equivalent_api_addresses_use_the_profile(base_url):
    assert input_tokens.count_input_tokens(request(), settings(llm_base_url=base_url))[1] == (
        "profile_tokenizer_with_margin"
    )


@pytest.mark.parametrize(
    "changes",
    [
        dict(llm_input_counter="utf8_upper_bound"),
        dict(llm_input_counter="unknown-profile"),
        dict(llm_base_url="https://example.invalid/v1"),
        dict(llm_base_url="http://api.deepseek.com/v1"),
        dict(llm_base_url="https://api.deepseek.com:444/v1"),
        dict(llm_base_url="https://api.deepseek.com/other"),
        dict(llm_base_url="https://api.deepseek.com.evil.invalid/v1"),
        dict(llm_base_url="https://api.deepseek.com/v1?mode=other"),
        dict(llm_base_url="https://api.deepseek.com/v1#other"),
        dict(llm_base_url="https://user@api.deepseek.com/v1"),
        dict(model_alias="deepseek-reasoner"),
    ],
)
def test_unknown_profiles_endpoints_and_models_keep_existing_byte_fallback(changes):
    value = request()
    assert input_tokens.count_input_tokens(value, settings(**changes)) == (
        upper_bound(value),
        "utf8_upper_bound",
    )


def test_legacy_settings_without_profile_keep_existing_byte_fallback():
    config = settings()
    del config.llm_input_counter
    value = request()
    assert input_tokens.count_input_tokens(value, config) == (
        upper_bound(value),
        "utf8_upper_bound",
    )


@pytest.mark.parametrize(
    "change",
    [
        dict(model="deepseek-reasoner"),
        dict(thinking=dict(type="enabled")),
        dict(response_format=dict(type="json_schema", json_schema=dict(type="object"))),
        dict(tools=[dict(type="function", function=dict(name="synthetic"))]),
        dict(tool_choice="auto"),
        dict(extra_provider_option="unknown"),
        dict(messages=[dict(role="user", content="单条消息")]),
        dict(messages=[dict(role="user", content="顺序"), dict(role="system", content="改变")]),
        dict(
            messages=[
                dict(role="system", content="system"),
                dict(role="user", content="user"),
                dict(role="assistant", content="history"),
            ]
        ),
        dict(
            messages=[
                dict(role="system", content="system", name="unrecognized"),
                dict(role="user", content="user"),
            ]
        ),
    ],
)
def test_unsupported_final_request_shapes_fall_back_in_full(change):
    value = request()
    value.update(change)
    assert input_tokens.count_input_tokens(value, settings()) == (
        upper_bound(value),
        "utf8_upper_bound",
    )


@pytest.mark.parametrize("field", ["thinking", "response_format"])
def test_implicit_provider_defaults_are_not_treated_as_a_fixed_profile(field):
    value = request()
    del value[field]
    assert input_tokens.count_input_tokens(value, settings()) == (
        upper_bound(value),
        "utf8_upper_bound",
    )


def test_profile_can_be_disabled_after_an_observed_provider_overage():
    value = request()
    assert input_tokens.count_input_tokens(value, settings(), profile_disabled=True) == (
        upper_bound(value),
        "utf8_upper_bound",
    )


def test_default_byte_counter_never_opens_the_optional_tokenizer(monkeypatch):
    loader = Mock(side_effect=AssertionError("unexpected tokenizer loading"))
    monkeypatch.setattr(input_tokens, "_load_tokenizer", loader)
    value = request()
    assert input_tokens.count_input_tokens(
        value, settings(llm_input_counter="utf8_upper_bound")
    ) == (
        upper_bound(value),
        "utf8_upper_bound",
    )
    loader.assert_not_called()


@pytest.mark.parametrize("content", [None, b"{}", b"\x00corrupt synthetic tokenizer"])
def test_missing_or_wrong_hash_assets_fall_back_without_a_download(tmp_path, monkeypatch, content):
    path = tmp_path / "tokenizer.json"
    if content is not None:
        path.write_bytes(content)
    monkeypatch.setattr(input_tokens, "ASSET_PATH", path)
    input_tokens._load_tokenizer.cache_clear()
    try:
        value = request()
        assert input_tokens.count_input_tokens(value, settings()) == (
            upper_bound(value),
            "utf8_upper_bound",
        )
    finally:
        input_tokens._load_tokenizer.cache_clear()


def test_oversized_optional_asset_falls_back_before_loading_it(tmp_path, monkeypatch):
    path = tmp_path / "tokenizer.json"
    with path.open("wb") as stream:
        stream.seek(input_tokens.MAX_TOKENIZER_BYTES)
        stream.write(b"x")
    monkeypatch.setattr(input_tokens, "ASSET_PATH", path)
    original_open = Path.open
    asset_open = Mock(side_effect=AssertionError("oversized asset should not open"))

    def checked_open(candidate, *args, **kwargs):
        if candidate == path:
            return asset_open(*args, **kwargs)
        return original_open(candidate, *args, **kwargs)

    monkeypatch.setattr(Path, "open", checked_open)
    input_tokens._load_tokenizer.cache_clear()
    try:
        value = request()
        assert input_tokens.count_input_tokens(value, settings()) == (
            upper_bound(value),
            "utf8_upper_bound",
        )
        asset_open.assert_not_called()
    finally:
        input_tokens._load_tokenizer.cache_clear()


@pytest.mark.parametrize("link_kind,parent", [("is_symlink", True), ("is_junction", False)])
def test_linked_asset_or_parent_is_rejected_before_open(tmp_path, monkeypatch, link_kind, parent):
    path = tmp_path / "tokenizer.json"
    path.write_bytes(b"synthetic linked asset")
    blocked = path.parent if parent else path
    monkeypatch.setattr(input_tokens, "ASSET_PATH", path)
    monkeypatch.setattr(Path, link_kind, lambda candidate: candidate == blocked)
    original_open = Path.open
    asset_open = Mock(side_effect=AssertionError("linked asset should not open"))

    def checked_open(candidate, *args, **kwargs):
        if candidate == path:
            return asset_open(*args, **kwargs)
        return original_open(candidate, *args, **kwargs)

    monkeypatch.setattr(Path, "open", checked_open)
    input_tokens._load_tokenizer.cache_clear()
    try:
        value = request()
        assert input_tokens.count_input_tokens(value, settings()) == (
            upper_bound(value),
            "utf8_upper_bound",
        )
        asset_open.assert_not_called()
    finally:
        input_tokens._load_tokenizer.cache_clear()


def test_missing_optional_tokenizer_runtime_falls_back(monkeypatch):
    original_import = builtins.__import__

    def without_tokenizers(name, *args, **kwargs):
        if name == "tokenizers":
            raise ImportError("synthetic missing optional runtime")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_tokenizers)
    input_tokens._load_tokenizer.cache_clear()
    try:
        value = request()
        assert input_tokens.count_input_tokens(value, settings()) == (
            upper_bound(value),
            "utf8_upper_bound",
        )
    finally:
        input_tokens._load_tokenizer.cache_clear()


def native(**changes):
    value = request(**changes)
    del value["response_format"]
    value.update(
        tools=[
            dict(
                type="function",
                function=dict(
                    name=name,
                    strict=True,
                    parameters=dict(
                        type="object",
                        properties=dict(query=dict(type="string")),
                        required=["query"],
                        additionalProperties=False,
                    ),
                ),
            )
            for name in ("keyword_search", "finish")
        ],
        tool_choice="required",
        parallel_tool_calls=True,
    )
    return value


def test_native_tools_count_their_json_and_a_template_reservation():
    # #40: compact tools JSON plus TOOLS_TEMPLATE_BASE + EACH per tool, then the margin.
    value = native()
    original = deepcopy(value)
    count, source = input_tokens.count_input_tokens(value, settings())
    tokenizer = input_tokens._load_tokenizer()
    tools = json.dumps(value["tools"], ensure_ascii=False, separators=(",", ":"))
    raw = (
        5
        + sum(
            len(tokenizer.encode(text, add_special_tokens=False).ids)
            for text in ("只返回 JSON。", "年报收入是多少？", tools)
        )
        + input_tokens.TOOLS_TEMPLATE_BASE
        + 2 * input_tokens.TOOLS_TEMPLATE_EACH
    )
    assert (count, source) == (math.ceil(raw * 1.10) + 128, "profile_tokenizer_with_margin")
    assert count < upper_bound(value) and value == original


def test_the_tool_template_reservation_covers_the_live_calibration():
    # Server template tokens measured on 2026-11-01 by the number of tools sent.
    for tools, measured in ((1, 231), (2, 252), (5, 325), (6, 333)):
        reserved = input_tokens.TOOLS_TEMPLATE_BASE + tools * input_tokens.TOOLS_TEMPLATE_EACH
        assert reserved >= measured


@pytest.mark.parametrize(
    "change",
    [
        dict(thinking=dict(type="enabled")),
        dict(response_format=dict(type="json_object")),
        dict(model="deepseek-reasoner"),
        dict(extra_provider_option="unknown"),
    ],
)
def test_native_requests_outside_the_profile_fall_back_in_full(change):
    value = native()
    value.update(change)
    assert input_tokens.count_input_tokens(value, settings()) == (
        upper_bound(value),
        "utf8_upper_bound",
    )
