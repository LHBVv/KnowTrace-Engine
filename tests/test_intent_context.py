"""Synthetic intent projection and real gateway preflight contracts."""

import json
import sys
import time
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_grounded_answer import response
from test_llm_gateway import connection, payload, settings

from kb_agent.grounding.grounded_answer import (
    _build_payload,
    build_payload,
    make_catalog,
    resolve_answer,
)
from kb_agent.grounding.intent_context import add_context, canonical_context, fit_context
from kb_agent.grounding.qa_common import QAError
from kb_agent.llm import openai_compatible as gateway
from kb_agent.llm.gateway import GatewayError
from kb_agent.llm.openai_compatible import OpenAICompatibleGateway


def context():
    return dict(
        version="conversation-intent-v1",
        topic="设备甲",
        constraints="保留适用范围",
        recent_turns=[dict(question="先前问题", answer=["旧答案 E99.S1 不是证据"])],
        earlier_questions=["较早问题"],
    )


def test_measure_counts_complete_request_without_generation_and_rechecks_later():
    request = payload()
    original = deepcopy(request)
    client = OpenAICompatibleGateway(settings())
    control = dict(token_limit=8192, deadline=time.monotonic() + 10)
    with patch.object(gateway, "HTTPConnection") as factory:
        measured = client.measure_bounded(request, **control)
    factory.assert_not_called()
    assert measured["input_tokens"] > 0 and measured["output_budget"] == 8
    assert measured["input_tokens_source"] == "utf8_upper_bound"
    assert "generation_ms" not in measured and request == original
    # A previous successful measurement never bypasses fresh capacity checks.
    control["token_limit"] = measured["input_tokens"] + measured["output_budget"]
    request["messages"][0]["content"] += "新增的上下文"
    with patch.object(gateway, "HTTPConnection") as factory:
        with pytest.raises(GatewayError, match="LLM_TOKEN_BUDGET_EXCEEDED"):
            client.complete_bounded(request, **control)
    factory.assert_not_called()


@pytest.mark.parametrize(
    "code,change",
    [
        ("LLM_CANCELLED", {"cancelled": lambda: True}),
        ("LLM_TIMEOUT", {"deadline": 0}),
        ("LLM_REQUEST_INVALID", {"token_limit": True}),
    ],
)
def test_invalid_or_cancelled_measure_never_connects(code, change):
    control = dict(token_limit=8192, deadline=time.monotonic() + 10, **{})
    control.update(change)
    with patch.object(gateway, "HTTPConnection") as factory:
        with pytest.raises(GatewayError, match=code):
            OpenAICompatibleGateway(settings()).measure_bounded(payload(), **control)
    factory.assert_not_called()


def test_measure_and_generate_same_request_without_content_mutation():
    request = payload()
    conn = connection({"synthetic": True})
    client = OpenAICompatibleGateway(settings())
    control = dict(token_limit=8192, deadline=time.monotonic() + 10)
    with patch.object(gateway, "HTTPConnection", return_value=conn) as factory:
        measured = client.measure_bounded(request, **control)
        factory.assert_not_called()
        result, metadata = client.complete_bounded(request, **control)
    assert result == {"synthetic": True}
    assert metadata["input_tokens"] == measured["input_tokens"]
    assert json.loads(conn.request.call_args.kwargs["body"]) == request
    factory.assert_called_once()


def test_context_cannot_supply_evidence_ids_and_none_keeps_legacy_bytes():
    catalog = make_catalog(
        [dict(text="设备甲属于区域一。", metadata=dict(source_id="a", location="1"))]
    )
    old = _build_payload("它在哪里？", catalog, "synthetic-local")
    assert build_payload("它在哪里？", catalog, "synthetic-local") == old
    source = context()
    prepared = build_payload("它在哪里？", catalog, "synthetic-local", memory=source)
    assert old["response_format"] == prepared["response_format"]
    old_body = json.loads(old["messages"][1]["content"])
    body = json.loads(prepared["messages"][1]["content"])
    assert {k: v for k, v in body.items() if k != "intent_context"} == old_body
    source["recent_turns"][0]["answer"].append("late mutation")
    assert body["intent_context"] == context()
    with pytest.raises(QAError):
        resolve_answer(
            response(["E99.S1"]), catalog, prepared, _payload_builder=lambda *args: prepared
        )
    with pytest.raises(QAError):
        resolve_answer(
            response(["E1.S1"]), catalog, prepared
        )  # No implicit trusting of arbitrary memory.
    with pytest.raises(QAError):
        add_context(prepared, context())


def test_fit_discards_whole_old_history_before_recent_and_preserves_mandatory_input():
    original = context()
    seen = []
    base = payload()
    # Use a valid two-message owned payload shape.
    base["messages"] = [
        {"role": "system", "content": "rules"},
        {
            "role": "user",
            "content": json.dumps(
                dict(question="当前问题", evidence=[dict(id="E1.S1", text="不可截断原文")])
            ),
        },
    ]

    def build(memory):
        return add_context(base, memory)

    def measure(request):
        seen.append(deepcopy(request))
        memory = json.loads(request["messages"][1]["content"])["intent_context"]
        if memory["earlier_questions"] or memory["recent_turns"]:
            raise GatewayError("LLM_CONTEXT_EXCEEDED")
        return dict(input_tokens=24, output_budget=8)

    selected, request, report = fit_context(original, build, measure)
    assert original == context() and len(seen) == 3
    assert report["removed"] == dict(earlier_questions=1, recent_turns=1)
    assert (
        selected["topic"] == original["topic"]
        and selected["constraints"] == original["constraints"]
    )
    for candidate in seen:
        body = json.loads(candidate["messages"][1]["content"])
        assert body["question"] == "当前问题" and body["evidence"] == [
            dict(id="E1.S1", text="不可截断原文")
        ]
        assert candidate["max_tokens"] == 8
    assert seen[-1] == request


@pytest.mark.parametrize(
    "code,attempts",
    [("LLM_TOKEN_BUDGET_EXCEEDED", 3), ("LLM_CANCELLED", 1), ("LLM_CONNECTION_FAILED", 1)],
)
def test_fit_exhaustion_or_non_capacity_error_never_retries_generation(code, attempts):
    seen = []

    def measure(request):
        seen.append(request)
        raise GatewayError(code)

    with pytest.raises(GatewayError, match=code):
        fit_context(context(), lambda value: value, measure)
    assert len(seen) == attempts


@pytest.mark.parametrize(
    "change",
    [
        {"evidence": [{"id": "E99.S1"}]},
        {"version": "unknown"},
        {"recent_turns": [dict(question="q", answer=["x" * 601])]},
        {"earlier_questions": ["x"] * 4},
        {"constraints": "bad\x00"},
        {"recent_turns": [dict(question=" ", answer=[])]},
        {"recent_turns": [dict(question="q", answer=[" " * 601 + "x"])]},
        {"earlier_questions": [" " * 1000 + "x"]},
    ],
)
def test_context_shape_rejects_unbounded_or_extra_data(change):
    value = dict(context(), **change)
    with pytest.raises(QAError):
        canonical_context(value)
