"""Self-authored cross-caller compatible-wire contracts; no model or network."""

import json
import sys
import time
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_native_actions import local_observations, reply

from kb_agent.agents.loop import AgentError, AgentLimits, PlannerLoop
from kb_agent.agents.planner import NATIVE_PARALLEL_CALLS, LocalPlanner
from kb_agent.config import LocalSettings
from kb_agent.grounding.grounded_answer import build_payload, make_catalog
from kb_agent.grounding.history_summary import build_summary_payload
from kb_agent.grounding.support_check import build_support_payload
from kb_agent.llm import openai_compatible as compatible


def settings(**changes):
    return LocalSettings(
        **{
            "llm_provider": "openai_compatible",
            "llm_base_url": "https://example.invalid/v1",
            "model_alias": "synthetic-chat",
            "llm_response_format": "json_object",
            "llm_thinking": "enabled",
            "context_tokens": 65536,
            "max_output_tokens": 1024,
            **changes,
        }
    )


class RecordingGateway(compatible.OpenAICompatibleGateway):
    """Keep the application receipt separately from the actual provider request."""

    def __init__(self, config):
        super().__init__(config)
        self.payloads = []
        self.completed = []

    def complete_bounded(self, payload, **control):
        before = deepcopy(payload)
        self.payloads.append(before)
        result = super().complete_bounded(payload, **control)
        assert payload == before
        self.completed.append(deepcopy(result))
        return result


def capture_transport(monkeypatch, response):
    sent = []

    def request(transport, payload):
        sent.append(deepcopy(payload))
        observer = transport.control.observer
        if observer is not None:
            observer(True)
            observer(False)
        return deepcopy(response)

    monkeypatch.setattr(compatible.OpenAICompatibleTransport, "request_json", request)
    return sent


def control():
    return {
        "output_tokens": 256,
        "token_limit": 32768,
        "deadline": time.monotonic() + 10,
        "cancelled": lambda: False,
    }


def complete_case(case, gateway):
    """Use each real caller-owned schema rather than a generic test schema."""
    model = gateway.settings.model_alias
    if case in {"plan", "finish"}:
        planner = LocalPlanner(gateway.settings, gateway=gateway)
        method = getattr(planner, case)
        return method("设备甲的预约条件？", local_observations(), **control())
    catalog = make_catalog(
        [
            {
                "text": "自编规则：设备甲仅限试用，至少提前三十分钟预约。",
                "metadata": {"source_id": "synthetic-doc", "location": "1"},
            }
        ]
    )
    if case == "answer":
        payload = build_payload("设备甲的预约条件？", catalog, model)
    elif case == "support":
        payload = build_support_payload(
            {
                "text": "设备甲仅限试用。",
                "kind": "fact",
                "evidence_ids": ["E1.S1"],
            },
            catalog,
            model,
        )
    else:
        assert case == "summary"
        payload = build_summary_payload(
            [
                {
                    "request_id": "1" * 32,
                    "corpus": "library",
                    "state": "completed",
                    "question": "设备甲的预约条件？",
                    "answer": {"claims": [{"text": "设备甲仅限试用。"}]},
                }
            ],
            model,
        )
    options = control()
    del options["output_tokens"]
    return gateway.complete_bounded(payload, **options)


@pytest.mark.parametrize("case", ["plan", "finish", "answer", "support", "summary"])
@pytest.mark.parametrize("response_format", ["json_object", "json_schema"])
def test_each_structured_caller_keeps_its_schema_and_original_receipt(
    monkeypatch, case, response_format
):
    response = {
        "choices": [{"finish_reason": "stop", "message": {"content": "{}"}}],
        "usage": {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40},
    }
    wire = capture_transport(monkeypatch, response)
    gateway = RecordingGateway(settings(llm_response_format=response_format))
    raw, metadata = complete_case(case, gateway)

    assert raw == response and metadata["accounted_tokens"] == 40
    assert len(wire) == len(gateway.payloads) == 1
    original, sent = gateway.payloads[0], wire[0]
    # Thinking is explicit provider configuration, never a mutation of saved input.
    assert sent["thinking"] == {"type": "enabled"}
    assert "thinking" not in original
    assert original["response_format"]["type"] == "json_schema"
    schema = original["response_format"]["json_schema"]["schema"]
    if response_format == "json_object":
        assert sent["response_format"] == {"type": "json_object"}
        messages = sent["messages"]
        original_messages = original["messages"]
        assert len(messages) == len(original_messages)
        assert [message["role"] for message in messages] == [
            message["role"] for message in original_messages
        ]
        leading_systems = next(
            (
                index
                for index, message in enumerate(original_messages)
                if message["role"] != "system"
            ),
            len(original_messages),
        )
        assert leading_systems > 0  # Each real caller already owns a system instruction.
        target = leading_systems - 1
        original_content = original_messages[target]["content"]
        encoded_schema = json.dumps(
            schema, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
        appended_instruction = (
            "\n\nReturn only a JSON object that conforms to the complete JSON Schema "
            "below. Do not include commentary or Markdown.\nJSON Schema:\n"
        )
        assert messages[target]["content"].startswith(original_content + appended_instruction)
        appended_schema = messages[target]["content"][
            len(original_content) + len(appended_instruction) :
        ]
        assert appended_schema == encoded_schema
        assert json.loads(appended_schema) == schema
        expected_messages = deepcopy(original_messages)
        expected_messages[target]["content"] += appended_instruction + encoded_schema
        assert messages == expected_messages  # Non-target messages and fields stay intact.
    else:
        assert sent["response_format"] == original["response_format"]
        assert sent["messages"] == original["messages"]

    measurement_options = control()
    del measurement_options["output_tokens"]
    original_receipt = deepcopy(original)
    measurement = gateway.measure_bounded(original, **measurement_options)
    assert measurement["input_tokens"] == metadata["input_tokens"]
    assert measurement["output_budget"] == metadata["output_budget"]
    assert original == original_receipt
    assert len(wire) == 1  # Measuring the exact request makes no transport call.

    # These narrowed values are carried inside the whole schema above.
    encoded = json.dumps(schema)
    if case == "plan":
        assert all(name in encoded for name in ("keyword_search", "read_context", "finish"))
    elif case == "finish":
        assert "answer_ready" in encoded and "lookup_incomplete" in encoded
    elif case == "answer":
        assert schema["properties"]["claims"]["items"]["properties"]["evidence_ids"]["items"][
            "enum"
        ] == ["E1.S1"]
    elif case == "support":
        assert set(schema["properties"]["verdict"]["enum"]) == {
            "direct",
            "inference",
            "unsupported",
            "unknown",
        }
    else:
        assert schema["properties"]["selected_ids"]["items"]["enum"] == ["T1.Q", "T1.A1"]


def test_native_planner_retains_function_contract_without_json_mode_instruction(monkeypatch):
    response = reply()
    wire = capture_transport(monkeypatch, response)
    gateway = RecordingGateway(settings(llm_action_mode="tools"))
    planner = LocalPlanner(gateway.settings, gateway=gateway)
    raw, _ = planner.plan("self-written question", [], **control())
    original, sent = gateway.payloads[0], wire[0]

    assert raw == response
    assert sent["messages"] == original["messages"]
    assert sent["tools"] == original["tools"]
    assert sent["tool_choice"] == "required"
    assert sent["parallel_tool_calls"] is True  # #40: a planning round takes a batch.
    assert "response_format" not in sent and "thinking" not in original
    assert sent["thinking"] == {"type": "enabled"}
    restored = planner.restore_response(raw, [])
    assert restored["native_response"] == response
    assert len(wire) == 1


@pytest.mark.parametrize("invalid_reply", ["length", "too_many_native_calls"])
def test_invalid_planning_reply_charges_reasoning_usage_before_rejecting_without_tools(
    monkeypatch, invalid_reply
):
    if invalid_reply == "length":
        response = {
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {
                        "content": '{"tool":"keyword_search","arguments":{"query":"fixture"}}',
                        "reasoning_content": "synthetic provider reasoning",
                    },
                }
            ]
        }
        mode = "json_schema"
    else:
        # One call more than a native planning round may carry (#40).
        response = reply()
        first = response["choices"][0]["message"]["tool_calls"][0]
        for index in range(2, NATIVE_PARALLEL_CALLS + 2):
            response["choices"][0]["message"]["tool_calls"].append(
                dict(deepcopy(first), id=f"call_synthetic_{index}")
            )
        mode = "tools"
    response["usage"] = {
        "prompt_tokens": 19,
        "completion_tokens": 73,
        "total_tokens": 92,
        "completion_tokens_details": {"reasoning_tokens": 70},
    }
    original_response = deepcopy(response)
    wire = capture_transport(monkeypatch, response)
    gateway = RecordingGateway(settings(llm_action_mode=mode))
    planner = LocalPlanner(gateway.settings, gateway=gateway)

    class Session:
        corpus_id = "synthetic-corpus"

        def __init__(self):
            self.executed = []
            self.closed = False

        def check_current(self):
            pass

        def execute(self, action):
            self.executed.append(action)
            raise AssertionError("Incomplete or parallel actions must stay inert")

        def close(self):
            self.closed = True

    session = Session()
    limits = AgentLimits(max_steps=2, max_tokens=32768, output_tokens=128, finish_reserve_tokens=0)
    with pytest.raises(AgentError, match="^AGENT_ACTION_INVALID$") as caught:
        PlannerLoop(planner, limits=limits).run("self-written question", session)

    plan, stop = caught.value.trace()[0], caught.value.trace()[-1]
    assert plan["usage_source"] == "provider"
    assert plan["usage_completion_tokens"] == 73  # Includes the 70 reasoning tokens.
    assert plan["accounted_tokens"] == stop["reserved_tokens"] == 92
    assert gateway.completed[0][0] == original_response
    assert gateway.completed[0][1]["accounted_tokens"] == 92
    assert response == original_response
    assert len(wire) == len(gateway.completed) == 1
    assert session.closed and session.executed == []
