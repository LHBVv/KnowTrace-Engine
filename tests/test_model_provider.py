"""Explicit model selection and application wiring, using self-authored fixtures only."""

import json
import os
import time
from copy import deepcopy
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from test_llm_gateway import connection, payload, settings
from test_qa_api import FakeGateway, FakeWorker

from kb_agent.api.app import create_app
from kb_agent.config import LocalSettings, load_settings, settings_text
from kb_agent.llm.factory import create_gateway
from kb_agent.llm.gateway import GatewayError
from kb_agent.llm.openai_compatible import OpenAICompatibleGateway, OpenAICompatibleTransport
from kb_agent.storage.qa_runs import RunStore


def cloud_settings(**overrides):
    values = dict(
        llm_provider="openai_compatible",
        llm_base_url="https://model.example.invalid/api/v1",
        llm_api_key_env="YOUR_API_KEY",
        model_alias="organization/model:version",
    )
    return LocalSettings(**(values | overrides))


def test_construction_never_discovers_credentials_or_contacts_models():
    local, cloud = LocalSettings(), cloud_settings()
    with (
        patch("os.environ.get", side_effect=AssertionError("secret value read")),
        patch(
            "kb_agent.llm.openai_compatible.HTTPConnection",
            side_effect=AssertionError("local network"),
        ),
        patch(
            "kb_agent.llm.openai_compatible.HTTPSConnection",
            side_effect=AssertionError("cloud network"),
        ),
    ):
        assert isinstance(create_gateway(local), OpenAICompatibleGateway)
        assert not create_gateway(local).ready()
        assert isinstance(create_gateway(cloud), OpenAICompatibleGateway)


def test_explicit_cloud_configuration_round_trips_without_a_secret(tmp_path):
    value = cloud_settings(
        llm_action_mode="tools",
        llm_response_format="json_object",
        llm_max_tokens_field="max_completion_tokens",
        llm_send_seed=True,
    )
    path = tmp_path / "model.toml"
    with patch.dict(os.environ, {"YOUR_API_KEY": "synthetic-secret"}):
        text = settings_text(value)
        path.write_text(text, encoding="utf-8")
        assert "synthetic-secret" not in text
        assert load_settings(path) == value


def test_unconfigured_endpoint_is_constructible_but_cannot_issue_a_request():
    client = create_gateway(LocalSettings())
    with patch("kb_agent.llm.openai_compatible.HTTPConnection") as connect:
        assert not client.ready()
        with pytest.raises(GatewayError, match="LLM_CONFIGURATION_REQUIRED"):
            client.complete({})
    connect.assert_not_called()


def test_anonymous_loopback_configuration_round_trips_as_explicit_toml(tmp_path):
    value = LocalSettings(llm_base_url="http://127.0.0.1:8080/v1", llm_auth="none")
    path = tmp_path / "model.toml"
    text = settings_text(value)
    assert 'llm_auth = "none"' in text and "llama_cpp" not in text
    path.write_text(text, encoding="utf-8")
    assert load_settings(path) == value


@pytest.mark.parametrize(
    "overrides",
    [
        {"llm_provider": "other"},
        {"llm_provider": "llama_cpp"},
        {"llm_auth": "auto"},
        {"llm_base_url": ""},
        {"llm_api_key_env": "BAD-N"},
        {"llm_action_mode": "auto"},
        {"llm_response_format": "text"},
        {"llm_max_tokens_field": "n"},
        {"llm_send_seed": 1},
        {"api_key": "synthetic-secret"},
    ],
)
def test_invalid_configuration_never_becomes_a_local_fallback(overrides):
    with pytest.raises(ValidationError):
        cloud_settings(**overrides)


def test_loopback_native_tool_payload_preserves_request_and_usage():
    from kb_agent.llm import openai_compatible as gateway

    request = payload()
    del request["response_format"]
    request.update(
        tools=[
            dict(
                type="function",
                function=dict(
                    name="finish", strict=True, parameters={"type": "object", "properties": {}}
                ),
            )
        ],
        tool_choice="required",
        parallel_tool_calls=False,
    )
    original = deepcopy(request)
    reply = dict(
        choices=[dict(finish_reason="tool_calls", message=dict(content=None, tool_calls=[]))],
        usage=dict(prompt_tokens=24, completion_tokens=2, total_tokens=26),
    )
    conn = connection(reply)
    with patch.object(gateway, "HTTPConnection", return_value=conn):
        response, metadata = OpenAICompatibleGateway(settings()).complete_with_metadata(request)
    assert request == original
    assert response == reply  # Caller rejects invalid native semantics after charging.
    assert metadata["accounted_tokens"] == 26
    assert metadata["input_tokens_source"] == "utf8_upper_bound"
    assert json.loads(conn.request.call_args.kwargs["body"]) == original


@pytest.mark.parametrize(
    "changes",
    [
        {"parallel_tool_calls": True},
        {"tool_choice": "auto"},
        {"tools": []},
        {"tools": [None]},
    ],
)
def test_gateway_rejects_unsupported_tools_without_connecting(changes):
    request = payload()
    del request["response_format"]
    request.update(tools=[], tool_choice="required", parallel_tool_calls=False)
    request.update(changes)
    with patch("kb_agent.llm.openai_compatible.HTTPConnection") as connect:
        with pytest.raises(GatewayError):
            OpenAICompatibleGateway(settings()).complete(request)
        connect.assert_not_called()


def test_api_selects_cloud_and_preserves_usage_without_local_endpoints(tmp_path):
    config = cloud_settings(
        data_dir=tmp_path, retrieval_profile="legacy-small", context_tokens=32768
    )
    worker, store = FakeWorker(), RunStore(tmp_path / "runs")
    seen = []

    def respond(transport, request):
        seen.append(deepcopy(request))
        rows = json.loads(request["messages"][1]["content"])["evidence"]
        answer = dict(
            status="supported",
            claims=[
                dict(text="Approval precedes finance.", kind="fact", evidence_ids=[rows[0]["id"]])
            ],
            missing_info=[],
        )
        return dict(
            choices=[dict(finish_reason="stop", message=dict(content=json.dumps(answer)))],
            usage=dict(prompt_tokens=45, completion_tokens=15, total_tokens=60),
        )

    with (
        patch.dict(os.environ, {config.llm_api_key_env: "synthetic-secret"}),
        patch.object(OpenAICompatibleTransport, "request_json", respond),
        patch(
            "kb_agent.llm.openai_compatible.HTTPConnection",
            side_effect=AssertionError("local endpoint"),
        ),
    ):
        app = create_app(config, worker=worker, store=store)
        with TestClient(app, base_url="http://127.0.0.1:8765") as client:
            for _ in range(100):
                if client.get("/ready").status_code == 200:
                    break
                time.sleep(0.001)
            result = client.post("/qa", json={"question": "Synthetic reimbursement sequence?"})
            assert result.status_code == 200, result.text
            run = store.load(result.json()["request_id"])
    assert len(seen) == 1
    assert seen[0]["model"] == config.model_alias
    metadata = run["model_call"]
    assert metadata["input_tokens_source"] == "utf8_upper_bound"
    assert metadata["usage_source"] == "provider"
    assert metadata["accounted_tokens"] == 60
    assert "token_count_matches" not in metadata


@pytest.mark.parametrize(
    "code,status",
    [
        ("LLM_CONFIGURATION_REQUIRED", 503),
        ("LLM_AUTH_FAILED", 503),
        ("LLM_RATE_LIMITED", 429),
    ],
)
def test_api_reports_fixed_model_configuration_auth_and_rate_errors(tmp_path, code, status):
    config = LocalSettings(data_dir=tmp_path, retrieval_profile="legacy-small")
    gateway = FakeGateway()
    with patch.object(gateway, "complete_with_metadata", side_effect=GatewayError(code)):
        app = create_app(
            config, worker=FakeWorker(), gateway=gateway, store=RunStore(tmp_path / "runs")
        )
        with TestClient(app, base_url="http://127.0.0.1:8765") as client:
            for _ in range(100):
                if client.get("/ready").status_code == 200:
                    break
                time.sleep(0.001)
            result = client.post("/qa", json={"question": "Synthetic provider error?"})
            assert result.status_code == status
            assert result.json()["error_code"] == code
            assert set(result.json()) == {"error_code", "request_id"}


@pytest.mark.parametrize("mode", [None, "enabled", "disabled"])
def test_thinking_setting_round_trips_without_an_implicit_default(tmp_path, mode):
    value = cloud_settings(llm_thinking=mode)
    assert LocalSettings().llm_thinking is None
    text = settings_text(value)
    if mode is None:
        assert "llm_thinking" not in text
    else:
        assert f'llm_thinking = "{mode}"' in text
    path = tmp_path / "model.toml"
    path.write_text(text, encoding="utf-8")
    assert load_settings(path) == value


@pytest.mark.parametrize("mode", ["auto", "ENABLED", "", True, False, 1, {"type": "disabled"}])
def test_thinking_setting_accepts_only_explicit_fixed_values(mode):
    with pytest.raises(ValidationError):
        cloud_settings(llm_thinking=mode)


def test_thinking_is_not_read_implicitly_from_environment():
    with patch.dict(os.environ, {"LLM_THINKING": "enabled"}):
        assert cloud_settings().llm_thinking is None
