"""Bounded claim checks and readback using synthetic IPC, model and source fixtures."""

import json
import sys
import time
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_conversation_api import create
from test_conversation_api import pipe as pipe_fixture
from test_conversation_api import session as session_fixture
from test_mixed_pipeline import rig as rig_fixture
from test_mixed_pipeline import run as run_mixed
from test_qa_tasks import settled, submit

from kb_agent.api.models import AnswerResponse
from kb_agent.grounding.grounded_answer import build_payload, make_catalog, resolve_answer
from kb_agent.grounding.support_check import MAX_TOKENS, OUTPUT_TOKENS, VERSION
from kb_agent.llm.gateway import GatewayError
from kb_agent.qa import support_generation
from kb_agent.qa.pipeline import PipelineError

session, rig = session_fixture, rig_fixture


@pytest.fixture
def pipe(tmp_path, monkeypatch):
    # The check is off by default until the business baseline compares on and off.
    settings, start = pipe_fixture.__wrapped__(tmp_path, monkeypatch)
    return settings.model_copy(update={"support_check": True}), start


def test_support_check_is_off_by_default(tmp_path):
    from kb_agent.config import LocalSettings

    assert LocalSettings(data_dir=tmp_path).support_check is False


def verdict(value="direct", *, finish="stop"):
    return dict(
        choices=[dict(finish_reason=finish, message=dict(content=json.dumps(dict(verdict=value))))]
    )


def controller_case(count=1):
    catalog = make_catalog(
        [dict(text="自编规定：先审核，再交财务。", metadata=dict(source_id="doc", location="1"))]
    )
    raw = dict(
        choices=[
            dict(
                finish_reason="stop",
                message=dict(
                    content=json.dumps(
                        dict(
                            status="supported",
                            claims=[
                                dict(text=f"自编结论{i}。", kind="fact", evidence_ids=["E1.S1"])
                                for i in range(count)
                            ],
                            missing_info=[],
                        )
                    )
                ),
            )
        ]
    )
    payload = build_payload("自编问题", catalog, "synthetic-local")
    answer = resolve_answer(raw, catalog, payload)
    run = dict(sent_catalog=catalog, sent_payload=payload, trace=[])
    saves, calls, observed = [], [], []

    def bounded(sent, **options):
        # The check must be durable before its local model call starts.
        assert saves[-1]["support_check"]["checks"][-1]["state"] == "started"
        calls.append((deepcopy(sent), options))
        options["observer"](True)
        options["observer"](False)
        return verdict(), dict(
            input_tokens=42,
            output_budget=OUTPUT_TOKENS,
            context_tokens=4096,
            preflight_ms=1,
            generation_ms=2,
        )

    pipeline = SimpleNamespace(
        settings=SimpleNamespace(
            context_tokens=4096, max_output_tokens=1024, model_alias="synthetic-local"
        ),
        store=SimpleNamespace(save=lambda value: saves.append(deepcopy(value))),
        gateway=SimpleNamespace(complete_bounded=bounded),
        model_uncertain=False,
    )
    control = SimpleNamespace(
        deadline=time.monotonic() + 600,
        cancelled=lambda: False,
        observe_model=observed.append,
        planning_budget=SimpleNamespace(steps=8, reserved_tokens=12000),
    )
    return SimpleNamespace(
        pipeline=pipeline,
        control=control,
        run=run,
        answer=answer,
        saves=saves,
        calls=calls,
        observed=observed,
        guard=lambda: None,
    )


def check(item):
    return support_generation.check_support(
        item.pipeline, item.control, item.run, item.answer, guard=item.guard
    )


def test_six_claim_checks_preserve_original_and_do_not_reopen_planning_allowance():
    item = controller_case(6)
    original = deepcopy(item.answer)
    result = check(item)
    assert result == original and item.answer == original
    assert len(item.calls) == 6
    assert item.run["support_check"]["version"] == VERSION
    assert all(row["state"] == "completed" for row in item.run["support_check"]["checks"])
    assert item.control.planning_budget.steps == 8
    assert item.control.planning_budget.reserved_tokens == 12000
    assert item.run["trace"][-1]["calls"] == 6
    assert item.observed == [True, False] * 6


def test_support_token_allowance_reserves_input_and_output_then_skips_remaining():
    item = controller_case(6)
    bounded = item.pipeline.gateway.complete_bounded

    def full_context(payload, **options):
        raw, metadata = bounded(payload, **options)
        metadata["input_tokens"] = options["token_limit"] - OUTPUT_TOKENS
        return raw, metadata

    item.pipeline.gateway.complete_bounded = full_context
    result = check(item)
    assert [options["token_limit"] for _, options in item.calls] == [4096, 4096, 3808]
    assert item.run["trace"][-1]["reserved_tokens"] == MAX_TOKENS
    assert item.run["support_check"]["checks"][3:] == [dict(state="skipped", reason="budget")] * 3
    assert result["status"] == "supported" and result["claims"] == item.answer["claims"]
    assert result["missing_info"] == ["有 3 条结论未完成支持校验，请核对原文"]


def test_support_deadline_uses_the_existing_request_deadline_without_retry(monkeypatch):
    item = controller_case(3)
    clock = [0]
    monkeypatch.setattr(support_generation, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    item.control.deadline = 90
    bounded = item.pipeline.gateway.complete_bounded

    def consumes_time(payload, **options):
        assert options["deadline"] == 90
        result = bounded(payload, **options)
        clock[0] = 90
        return result

    item.pipeline.gateway.complete_bounded = consumes_time
    result = check(item)
    assert len(item.calls) == 1 and result["claims"] == item.answer["claims"]
    assert result["missing_info"] == ["有 2 条结论未完成支持校验，请核对原文"]
    assert (
        item.run["support_check"]["checks"][1:] == [dict(state="skipped", reason="time_limit")] * 2
    )


@pytest.mark.parametrize("code", ["LLM_CONTEXT_EXCEEDED", "LLM_TOKEN_BUDGET_EXCEEDED"])
def test_capacity_preflight_skips_the_claim_without_a_generation_retry(code):
    item = controller_case()
    attempts = []

    def capacity(payload, **options):
        attempts.append(True)
        raise GatewayError(code)

    item.pipeline.gateway.complete_bounded = capacity
    result = check(item)
    assert attempts == [True] and not item.pipeline.model_uncertain
    assert item.run["support_check"]["checks"] == [dict(state="skipped", reason=code)]
    assert result["status"] == "supported" and result["claims"] == item.answer["claims"]
    assert result["missing_info"] == ["有 1 条结论未完成支持校验，请核对原文"]


def test_output_capability_skips_checks_before_calling_the_model():
    item = controller_case()
    item.pipeline.settings.max_output_tokens = OUTPUT_TOKENS - 1
    result = check(item)
    assert not item.calls
    assert item.run["support_check"]["checks"] == [dict(state="skipped", reason="output_limit")]
    assert result["status"] == "supported" and result["claims"] == item.answer["claims"]
    assert result["missing_info"] == ["有 1 条结论未完成支持校验，请核对原文"]


def test_malformed_completed_reply_becomes_unknown_and_is_not_repaired():
    item = controller_case()
    bounded = item.pipeline.gateway.complete_bounded

    def truncated(payload, **options):
        _, metadata = bounded(payload, **options)
        return verdict(finish="length"), metadata

    item.pipeline.gateway.complete_bounded = truncated
    result = check(item)
    assert len(item.calls) == 1 and result["claims"] == item.answer["claims"]
    assert result["status"] == "supported"
    assert result["missing_info"] == ["有 1 条结论未完成支持校验，请核对原文"]
    assert item.saves[-1]["support_check"]["checks"][0]["response"] == verdict(finish="length")


def test_invalid_gateway_metadata_is_saved_then_fails_without_retry():
    item = controller_case(2)
    bounded = item.pipeline.gateway.complete_bounded

    def invalid(payload, **options):
        raw, metadata = bounded(payload, **options)
        metadata["input_tokens"] = True
        return raw, metadata

    item.pipeline.gateway.complete_bounded = invalid
    with pytest.raises(GatewayError, match="LLM_RESPONSE_INVALID"):
        check(item)
    assert len(item.calls) == 1 and not item.pipeline.model_uncertain
    row = item.saves[-1]["support_check"]["checks"][0]
    assert row["state"] == "completed" and row["metadata"]["input_tokens"] is True


@pytest.mark.parametrize("code", ["QA_CANCELLED", "LIBRARY_ACCESS_BLOCKED"])
def test_cancel_or_revocation_after_reply_discards_projection_and_stops_later_calls(code):
    item = controller_case(2)
    bounded = item.pipeline.gateway.complete_bounded
    interrupted = [False]

    def guard():
        if interrupted[0]:
            raise PipelineError(code)

    def interrupt(payload, **options):
        result = bounded(payload, **options)
        interrupted[0] = True
        return result

    item.guard = guard
    item.pipeline.gateway.complete_bounded = interrupt
    with pytest.raises(PipelineError, match=code):
        check(item)
    assert len(item.calls) == 1 and not item.pipeline.model_uncertain
    assert item.saves[-1]["support_check"]["checks"][0]["state"] == "completed"


def test_unknown_model_completion_never_retries_and_needs_no_restart():
    item = controller_case(2)
    attempts = []

    def uncertain(payload, **options):
        attempts.append(True)
        options["observer"](True)
        raise GatewayError("LLM_TIMEOUT")

    item.pipeline.gateway.complete_bounded = uncertain
    with pytest.raises(GatewayError, match="LLM_TIMEOUT"):
        check(item)
    assert attempts == [True] and not item.pipeline.model_uncertain  # #22 0f
    assert item.observed == [True]
    assert item.saves[-1]["support_check"]["checks"][0]["state"] == "started"


def set_verdict(gateway, value, monkeypatch):
    complete = gateway.complete_with_metadata

    def changed(payload):
        raw, metadata = complete(payload)
        if payload["response_format"]["json_schema"]["name"] == "claim_support_v1":
            return verdict(value), metadata
        return raw, metadata

    monkeypatch.setattr(gateway, "complete_with_metadata", changed)


@pytest.mark.parametrize("strategy", ["fixed", "agent"])
def test_library_checks_drop_unsupported_downgrade_inference_and_replay_two_turns(
    session, monkeypatch, strategy
):
    client, app, gateway = session
    conversation = create(client)
    set_verdict(gateway, "unsupported", monkeypatch)
    first = submit(client, strategy=strategy, conversation_id=conversation["conversation_id"])
    result = settled(client, first)
    assert result["state"] == "completed", result
    rejected = result["result"]
    assert rejected["status"] == "insufficient" and rejected["claims"] == []
    assert "未被所引原文完整支持" in rejected["missing_info"][0]

    set_verdict(gateway, "inference", monkeypatch)
    second = submit(client, strategy=strategy, conversation_id=conversation["conversation_id"])
    result = settled(client, second)
    assert result["state"] == "completed", result
    downgraded = result["result"]
    assert downgraded["claims"][0]["kind"] == "inference"
    assert downgraded["semantic_review"] == "pending"
    assert len(gateway.calls) == 2 and len(gateway.support_calls) == 2
    raw = app.state.pipeline.store.load(second)
    assert (
        json.loads(raw["raw_response"]["choices"][0]["message"]["content"])["claims"][0]["kind"]
        == "fact"
    )

    before = (len(gateway.calls), len(gateway.support_calls))
    assert AnswerResponse.model_validate(app.state.pipeline.result(first)).model_dump() == rejected
    assert (
        AnswerResponse.model_validate(app.state.pipeline.result(second)).model_dump() == downgraded
    )
    turns = client.get("/conversations/" + conversation["conversation_id"]).json()["turns"]
    assert [turn["result"] for turn in turns] == [rejected, downgraded]
    assert (len(gateway.calls), len(gateway.support_calls)) == before

    # A forged check on an earlier turn also invalidates its dependent turn.
    raw = app.state.pipeline.store.load(first)
    raw["support_check"]["checks"][0]["payload"]["model"] = "forged-local"
    app.state.pipeline.store.save(raw)
    with pytest.raises(PipelineError, match="CONVERSATION_CONTEXT_UNAVAILABLE"):
        app.state.pipeline.result(second)
    assert (len(gateway.calls), len(gateway.support_calls)) == before


@pytest.mark.parametrize("strategy", ["fixed", "agent"])
def test_unknown_library_checks_preserve_claims_in_result_and_conversation_readback(
    session, monkeypatch, strategy
):
    client, app, gateway = session
    conversation = create(client)
    set_verdict(gateway, "unknown", monkeypatch)
    identifier = submit(client, strategy=strategy, conversation_id=conversation["conversation_id"])
    task = settled(client, identifier)
    assert task["state"] == "completed", task
    result = task["result"]
    raw = app.state.pipeline.store.load(identifier)
    original = resolve_answer(
        raw["raw_response"],
        raw["sent_catalog"],
        raw["sent_payload"],
        _payload_builder=lambda *args: raw["sent_payload"],
    )
    assert result["status"] == "supported"
    assert [
        {key: claim[key] for key in ("text", "kind", "evidence_ids")} for claim in result["claims"]
    ] == [
        {key: claim[key] for key in ("text", "kind", "evidence_ids")}
        for claim in original["claims"]
    ]
    assert [c["supporting_quote"] for c in result["claims"][0]["citations"]] == [
        c["supporting_quote"] for c in original["claims"][0]["citations"]
    ]
    assert result["claims"][0]["kind"] == "fact"
    assert result["missing_info"][-1] == "有 1 条结论未完成支持校验，请核对原文"
    assert result["semantic_review"] == "pending"

    before = (len(gateway.calls), len(gateway.support_calls))
    assert (
        AnswerResponse.model_validate(app.state.pipeline.result(identifier)).model_dump() == result
    )
    turns = client.get("/conversations/" + conversation["conversation_id"]).json()["turns"]
    assert turns[0]["result"] == result
    assert (len(gateway.calls), len(gateway.support_calls)) == before


def test_mixed_checks_replay_the_projection_and_block_a_tampered_receipt(rig, monkeypatch):
    item = rig()
    set_verdict(item.gateway, "inference", monkeypatch)
    result = run_mixed(item)
    assert result["claims"][0]["kind"] == "inference"
    assert len(item.gateway.calls) == 1 and len(item.gateway.support_calls) == 1
    assert item.pipeline.result(item.control.identifier) == result
    assert len(item.gateway.calls) == 1 and len(item.gateway.support_calls) == 1
    raw = item.pipeline.store.load(item.control.identifier)
    raw["support_check"]["checks"][0]["payload"]["model"] = "forged-local"
    item.pipeline.store.save(raw)
    with pytest.raises(PipelineError, match="WEB_ACCESS_BLOCKED"):
        item.pipeline.result(item.control.identifier)
    assert len(item.gateway.calls) == 1 and len(item.gateway.support_calls) == 1
