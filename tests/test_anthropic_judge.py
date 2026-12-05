"""#57/#91 second judge vendor: Claude behind the gateway contract, with a fake SDK client."""

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.config import LocalSettings
from kb_agent.evaluation import quality_review as review
from kb_agent.evaluation.recording import RecordedGateway
from kb_agent.llm.anthropic_judge import AnthropicJudgeGateway
from kb_agent.llm.factory import create_gateway
from kb_agent.llm.gateway import GatewayError

ENV = "KNOWTRACE_TEST_CLAUDE_JUDGE_KEY"


def settings(**changes):
    values = dict(
        llm_provider="anthropic",
        model_alias="claude-sonnet-5-5",
        llm_api_key_env=ENV,
        llm_reasoning_effort="low",
        context_tokens=131072,
        max_output_tokens=4096,
    )
    return LocalSettings(**(values | changes))


class FakeClient:
    def __init__(self, reply, stop="end_turn", fail=None):
        self.sent, self.reply, self.stop, self.fail = [], reply, stop, fail
        self.messages = self

    def create(self, **request):
        self.sent.append(request)
        if self.fail is not None:
            raise self.fail
        return SimpleNamespace(
            model="claude-sonnet-5-5",
            stop_reason=self.stop,
            content=[SimpleNamespace(type="thinking", thinking=""),
                     SimpleNamespace(type="text", text=json.dumps(self.reply, ensure_ascii=False))],
            usage=SimpleNamespace(input_tokens=900, output_tokens=40,
                                  cache_read_input_tokens=100, cache_creation_input_tokens=0),
        )  # fmt: skip


def gateway(client, made=None):
    def factory(key, timeout):
        if made is not None:
            made.append((key == "secret-value", timeout > 0))
        return client

    return AnthropicJudgeGateway(settings(), client_factory=factory)


def unit():
    material = dict(question="自编公司 2025 年营业收入是多少？", previous_questions=[],
                    type="assertion", assertion="营业收入 12 亿元", claim_type="fact",
                    cited=[dict(text="营业收入 12 亿元", source="900001/a.pdf", location="第 3 页")])  # fmt: skip
    return dict(id="assertion:0", kind="assertion", material=material)


def test_settings_accept_anthropic_only_as_a_judge_without_base_url():
    assert settings().llm_provider == "anthropic"
    assert isinstance(create_gateway(settings()), AnthropicJudgeGateway)
    for bad in (dict(llm_base_url="https://example.invalid"), dict(llm_reasoning_effort=None),
                dict(llm_reasoning_effort="none")):  # fmt: skip
        with pytest.raises(ValueError):
            settings(**bad)


def test_a_judge_request_goes_out_with_structured_output_and_comes_back_compatible(monkeypatch):
    monkeypatch.setenv(ENV, "secret-value")
    client, made = FakeClient(dict(verdict="supported", reason="引文写明 12 亿元。")), []
    recorded = RecordedGateway(gateway(client, made), Path(__file__).parent / "unused.json")
    recorded.save = lambda: None  # nothing written by this test
    value = review.screen_unit_v4(unit(), recorded, settings())
    assert value["verdict"] == "supported"
    [sent] = client.sent
    assert made == [(True, True)]
    assert set(sent) == {"model", "max_tokens", "system", "messages", "output_config"}
    assert sent["system"] == review.PROMPT_V4 and sent["messages"][0]["role"] == "user"
    assert sent["output_config"]["format"]["schema"] == review.SCHEMA
    assert sent["output_config"]["effort"] == "low"
    # The call record reads usage as for any compatible provider (cache reads included).
    [row] = recorded.calls
    assert row["phase"] == "quality_review_v4"
    assert row["usage"] == dict(status="reported", input_tokens=1000, output_tokens=40)


def test_failures_are_gateway_codes_and_nothing_is_resent(monkeypatch):
    monkeypatch.setenv(ENV, "secret-value")
    payload = review_payload()
    limited = type("RateLimitError", (Exception,), {"status_code": 429})()
    client = FakeClient({}, fail=limited)
    with pytest.raises(GatewayError) as caught:
        gateway(client).complete_bounded(
            payload, token_limit=131072, deadline=time.monotonic() + 30
        )
    assert caught.value.code == "LLM_RATE_LIMITED" and len(client.sent) == 1
    # A truncated or refused reply is returned with a non-stop finish reason; the judge fails it.
    response, _ = gateway(FakeClient({}, stop="max_tokens")).complete_bounded(
        payload, token_limit=131072, deadline=time.monotonic() + 30
    )
    assert response["choices"][0]["finish_reason"] == "length"
    # Only judge-shaped requests: tools, streaming or extra turns are refused before sending.
    for change in (dict(tools=[]), dict(stream=True),
                   dict(messages=payload["messages"] + [dict(role="user", content="x")])):  # fmt: skip
        client = FakeClient({})
        with pytest.raises(GatewayError):
            gateway(client).complete_bounded(
                payload | change, token_limit=131072, deadline=time.monotonic() + 30
            )
        assert client.sent == []


def test_a_missing_key_fails_before_any_client_is_made(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    made = []
    with pytest.raises(GatewayError) as caught:
        gateway(FakeClient({}), made).complete_bounded(
            review_payload(), token_limit=131072, deadline=time.monotonic() + 30
        )
    assert caught.value.code == "LLM_CONFIGURATION_REQUIRED" and made == []
    assert gateway(FakeClient({})).ready() is False


def review_payload():
    return dict(
        model="claude-sonnet-5-5",
        messages=[dict(role="system", content="规则"), dict(role="user", content="{}")],
        temperature=0,
        seed=42,
        max_tokens=2048,
        stream=False,
        response_format=dict(type="json_schema", json_schema=dict(name="quality_review_v4",
                                                                  strict=True, schema=review.SCHEMA)),
    )  # fmt: skip
