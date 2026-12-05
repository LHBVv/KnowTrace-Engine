"""Synthetic input receipts capture final payloads without retrying or changing transport."""

import json
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_agent_progress import BODY, read

from kb_agent.config import LocalSettings
from kb_agent.evaluation.common import digest
from kb_agent.evaluation.recording import RecordedGateway, RecordedPlanner, write_json
from kb_agent.llm.openai_compatible import OpenAICompatibleGateway


def gateway(complete, tmp_path):
    return RecordedGateway(
        SimpleNamespace(complete_bounded=complete),
        tmp_path / "model-calls.json",
        planning_directory=tmp_path / "planning-inputs",
    )


def payload(phase="readonly_agent_action"):
    return dict(
        messages=[dict(role="user", content="自编材料")],
        response_format=dict(json_schema=dict(name=phase)),
    )


@pytest.mark.parametrize("method", ["plan", "finish"])
def test_capture_is_after_alias_and_memory_projection_and_keeps_schema_budget(tmp_path, method):
    settings = LocalSettings()
    original_events, actual = [], []
    observations = [
        dict(
            action=dict(tool="keyword_search", arguments=dict(query="自编", top_k=5)),
            result=dict(
                data=dict(
                    returned=1,
                    hits=[
                        dict(
                            ref_id="L" + "a" * 32 + "_1",
                            doc_id="b" * 32,
                            source="自编.txt",
                            location="自编段落",
                            match_start=0,
                            match_end=20,
                            preview=BODY[:20],
                            preview_truncated=False,
                        )
                    ],
                )
            ),
        )
    ]
    value = read(0, 20)
    value["context"]["source"]["source"] = "自编.txt"
    observations.append(
        dict(
            action=dict(
                tool="read_context",
                arguments=dict(
                    ref_id=observations[0]["result"]["data"]["hits"][0]["ref_id"],
                    start=0,
                    max_chars=20,
                ),
            ),
            result=dict(data=value),
        )
    )

    def complete(request, **control):
        OpenAICompatibleGateway(settings)._snapshot(request)
        actual.append(deepcopy(request))
        assert control["token_limit"] == 2048 and control["deadline"] == 999
        control["observer"](True)
        control["observer"](False)
        action = (
            dict(tool="finish", arguments=dict(decision="answer_ready", context_ids=["C1"]))
            if method == "finish"
            else dict(tool="read_context", arguments=dict(ref_id="L1", start=0, max_chars=20))
        )
        return dict(
            choices=[dict(finish_reason="stop", message=dict(content=json.dumps(action)))],
            usage=dict(prompt_tokens=30, completion_tokens=10),
        ), dict(input_tokens=31, output_budget=64)

    captured = gateway(complete, tmp_path)
    captured.key = "synthetic/t2/agent"
    context = dict(
        version="conversation-intent-v1",
        topic="自编讨论对象",
        constraints="",
        recent_turns=[],
        earlier_questions=[],
    )
    memory = SimpleNamespace(fit=lambda build, **control: (None, build(context)))
    planner = RecordedPlanner(settings, gateway=captured)
    response, _ = getattr(planner, method)(
        "自编追问",
        observations,
        output_tokens=64,
        token_limit=2048,
        deadline=999,
        cancelled=lambda: False,
        observer=original_events.append,
        memory=memory,
    )
    planner.restore_response(response, observations)
    descriptor = captured.calls[0]["planning_input"]
    saved = json.loads((tmp_path / descriptor["path"]).read_text(encoding="utf-8"))
    assert saved["payload"] == actual[0]
    assert digest(saved) == descriptor["record_sha256"]
    assert saved["payload_sha256"] == digest(actual[0])
    body = json.loads(actual[0]["messages"][1]["content"])
    assert body["intent_context"] == context
    projected = body[
        "untrusted_read_contexts" if method == "finish" else "untrusted_tool_observations"
    ]
    current = projected[-1] if method == "finish" else projected[-1]["data"]
    assert current["context"]["context_id"] == "C1"
    assert current["context"]["text"] == BODY[:20]
    assert captured.calls[0]["schema_valid"] is True and original_events == [True, False]
    observations[-1]["result"]["data"]["context"]["text"] = "后来修改"
    assert json.loads((tmp_path / descriptor["path"]).read_text(encoding="utf-8")) == saved


@pytest.mark.parametrize("failure", ["input", "descriptor", "attempt"])
def test_failed_input_or_before_send_receipt_blocks_post_and_future_calls(tmp_path, failure):
    posts, invocations = [], []

    def complete(request, **control):
        invocations.append(1)
        control["observer"](True)
        posts.append(1)
        raise AssertionError("No completion POST should be reached")

    captured = gateway(complete, tmp_path)

    def save(path, value):
        if (failure == "input" and path.parent.name == "planning-inputs") or (
            path.name == "model-calls.json"
            and value["calls"]
            and (
                (failure == "descriptor" and "planning_input" in value["calls"][-1])
                or (failure == "attempt" and value["calls"][-1]["attempted"])
            )
        ):
            raise OSError("Synthetic write failure")
        write_json(path, value)

    with patch("kb_agent.evaluation.recording.write_json", side_effect=save):
        with pytest.raises(ValueError if failure == "attempt" else OSError):
            captured.complete_bounded(payload())
        with pytest.raises(ValueError, match="RECORD_FAILED"):
            captured.complete_bounded(payload())
    assert not posts and captured.write_failed
    assert len(invocations) == (1 if failure == "attempt" else 0)


@pytest.mark.parametrize("failure", ["preflight", "after_send"])
def test_key_and_attempt_binding_retains_failed_calls_without_retry(tmp_path, failure):
    def complete(request, **control):
        if failure == "after_send":
            control["observer"](True)
        raise ValueError("Synthetic failure")

    captured = gateway(complete, tmp_path)
    for key in ("synthetic/t1/agent", "synthetic/t2/agent", "synthetic/t2/agent"):
        captured.key = key
        with pytest.raises(ValueError, match="Synthetic failure"):
            captured.complete_bounded(payload())
    assert len(captured.calls) == 3
    for index, row in enumerate(captured.calls, 1):
        descriptor = row["planning_input"]
        record = json.loads((tmp_path / descriptor["path"]).read_text(encoding="utf-8"))
        assert record["key"] == row["key"] and record["call_index"] == index
        assert record["planning_ordinal"] == (2 if index == 3 else 1)
        assert row["attempted"] is (failure == "after_send") and not row["returned"]


def test_fixed_answer_summary_and_judge_do_not_capture_planning_bodies(tmp_path):
    def complete(request, **control):
        control["observer"](True)
        control["observer"](False)
        return {}, {}

    captured = gateway(complete, tmp_path)
    for phase in ("grounded_answer", "history_summary_extract_v1", "quality_review_v1"):
        captured.complete_bounded(payload(phase))
    assert not list((tmp_path / "planning-inputs").iterdir())
    assert all("planning_input" not in r for r in captured.calls)


def test_oversized_input_is_not_truncated_or_submitted(tmp_path):
    calls = []
    captured = gateway(lambda *args, **kwargs: calls.append(1), tmp_path)
    request = payload()
    request["messages"][0]["content"] = "自编" * (256 * 1024)
    with pytest.raises(ValueError, match="RECORD_FAILED"):
        captured.complete_bounded(request)
    assert captured.write_failed and not calls
    assert not list((tmp_path / "planning-inputs").iterdir())


def test_native_planner_calls_get_their_phase_from_the_tools():
    # #40: a native call carries tools, not a named response format.
    from kb_agent.evaluation.recording import _phase

    def tools(*names):
        return dict(tools=[dict(type="function", function=dict(name=n)) for n in names])

    assert _phase(tools("keyword_search", "finish")) == "readonly_agent_action"
    assert _phase(tools("finish")) == "readonly_agent_finish"
    assert _phase(payload("grounded_answer")) == "grounded_answer"
    assert _phase(dict(messages=[])) == "unknown"
