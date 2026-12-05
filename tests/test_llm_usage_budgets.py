"""Completed/uncertain usage through synthetic summary and support controllers."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_summary_generation import counts
from test_summary_generation import graph as graph_fixture
from test_summary_generation import summary as summary_fixture
from test_support_generation import check, controller_case

from kb_agent.agents.loop import AgentError
from kb_agent.grounding.history_summary import SummaryError, validate_summary_metadata
from kb_agent.grounding.support_check import project_support
from kb_agent.llm.gateway import GatewayError
from kb_agent.llm.usage import completion_metadata
from kb_agent.qa.summary_generation import prepare_summary

graph, summary = graph_fixture, summary_fixture


def provider(prompt=30, completion=2):
    return dict(
        prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion
    )


@pytest.mark.parametrize("reported,expected", [(True, 32), (False, 456)])
@pytest.mark.parametrize("context_tokens", [4096, 32768, 1048576])
def test_summary_settles_known_usage_and_replays_with_original_attribution(
    summary, reported, expected, context_tokens
):
    s = summary
    s.p.settings.context_tokens = context_tokens
    original = s.p.gateway.complete_bounded
    s.p.gateway.usage_accounting = True

    def complete(payload, **options):
        assert options["token_limit"] == 4096
        raw, metadata = original(payload, **options)
        if reported:
            raw["usage"] = provider()
        metadata["context_tokens"] = context_tokens
        metadata["input_tokens_source"] = "utf8_upper_bound"
        return raw, completion_metadata(raw, metadata)

    s.p.gateway.complete_bounded = complete
    prepare_summary(s.p, s.control, s.record)
    assert len(s.calls) == 1 and s.control.planning_budget.reserved_tokens == expected
    assert s.record["summary_attempt"]["state"] == "completed"
    assert s.record["memory"]["version"] == 2
    metadata = s.record["memory"]["summary"]["metadata"]
    assert metadata["accounted_tokens"] == expected
    assert metadata["input_tokens_source"] == "utf8_upper_bound"
    assert metadata["context_tokens"] == context_tokens
    assert s.record["trace"][-1]["accounted_tokens"] == expected
    s.control.memory.check()  # Pure frozen receipt replay, no new generation.
    assert len(s.calls) == 1


@pytest.mark.parametrize("failure", ["transport", "unclosed", "bad_metadata", "overage"])
def test_summary_keeps_uncertain_upper_bound_and_records_provider_overage(summary, failure):
    s = summary
    original = s.p.gateway.complete_bounded
    s.p.gateway.usage_accounting = True
    calls = []

    def complete(payload, **options):
        calls.append(1)
        if failure in {"transport", "unclosed"}:
            options["observer"](True)
            if failure == "transport":
                raise GatewayError("LLM_TIMEOUT")
            return {}, completion_metadata({}, counts())
        raw, metadata = original(payload, **options)
        raw["usage"] = provider(5000, 1) if failure == "overage" else provider()
        value = completion_metadata(raw, metadata)
        if failure == "bad_metadata":
            value["accounted_tokens"] = 0
        return raw, value

    s.p.gateway.complete_bounded = complete
    with pytest.raises((AgentError, GatewayError)):
        prepare_summary(s.p, s.control, s.record)
    assert calls == [1]
    expected = 5001 if failure == "overage" else 4096
    assert s.control.planning_budget.reserved_tokens == expected
    assert s.record["summary_attempt"]["state"] == "failed"
    assert s.record["memory"]["version"] == 1
    assert s.record["trace"][-1]["reserved_tokens"] == expected


@pytest.mark.parametrize("reported,expected", [(True, 192), (False, 1020)])
def test_support_aggregate_and_replay_share_same_completed_usage(reported, expected):
    item = controller_case(6)
    original = item.pipeline.gateway.complete_bounded
    item.pipeline.gateway.usage_accounting = True

    def complete(payload, **options):
        raw, metadata = original(payload, **options)
        if reported:
            raw["usage"] = provider()
        return raw, completion_metadata(raw, metadata)

    item.pipeline.gateway.complete_bounded = complete
    result = check(item)
    event = item.run["trace"][-1]
    assert event["reserved_tokens"] == event["accounted_tokens"] == expected
    assert event["usage_total_tokens"] == expected and event["calls"] == 6
    assert event["usage_source"] == ("provider" if reported else "conservative_estimate")
    replayed = project_support(
        item.answer, item.run["sent_catalog"], item.run["support_check"], "synthetic-local"
    )
    assert replayed == result == item.answer and len(item.calls) == 6


@pytest.mark.parametrize("failure", ["transport", "unclosed", "closed_transport", "bad_metadata"])
def test_support_unknown_or_bad_accounting_keeps_limit_and_stops(failure):
    item = controller_case(3)
    original = item.pipeline.gateway.complete_bounded
    item.pipeline.gateway.usage_accounting = True
    calls = []

    def complete(payload, **options):
        calls.append(1)
        if failure != "bad_metadata":
            options["observer"](True)
            if failure == "closed_transport":
                options["observer"](False)
            if failure != "unclosed":
                raise GatewayError("LLM_TIMEOUT")
            return {}, completion_metadata(
                {},
                dict(
                    input_tokens=42,
                    output_budget=128,
                    context_tokens=4096,
                    preflight_ms=1,
                    generation_ms=2,
                ),
            )
        raw, metadata = original(payload, **options)
        raw["usage"] = provider()
        value = completion_metadata(raw, metadata)
        value["accounted_tokens"] = False
        return raw, value

    item.pipeline.gateway.complete_bounded = complete
    with pytest.raises(GatewayError):
        check(item)
    assert calls == [1] and len(item.run["support_check"]["checks"]) == 1
    event = item.run["trace"][-1]
    assert event["reserved_tokens"] == event["accounted_tokens"] == 4096
    assert event["usage_source"] == "conservative_estimate"
    # #22 0f: an interrupted call no longer marks the pipeline for a restart.
    assert not item.pipeline.model_uncertain


def test_support_overage_records_actual_usage_before_terminating_next_call():
    item = controller_case(6)
    original = item.pipeline.gateway.complete_bounded
    item.pipeline.gateway.usage_accounting = True

    def complete(payload, **options):
        raw, metadata = original(payload, **options)
        raw["usage"] = provider(3000, 100)
        return raw, completion_metadata(raw, metadata)

    item.pipeline.gateway.complete_bounded = complete
    with pytest.raises(GatewayError, match="LLM_TOKEN_BUDGET_EXCEEDED"):
        check(item)
    assert len(item.calls) == 4
    assert [options["token_limit"] for _, options in item.calls] == [4096, 4096, 4096, 2700]
    event = item.run["trace"][-1]
    assert event["reserved_tokens"] == event["accounted_tokens"] == 12400
    assert event["usage_source"] == "provider"


def test_completed_support_usage_is_charged_before_late_guard_failure():
    item = controller_case(2)
    original = item.pipeline.gateway.complete_bounded
    item.pipeline.gateway.usage_accounting = True

    def complete(payload, **options):
        raw, metadata = original(payload, **options)
        raw["usage"] = provider()
        return raw, completion_metadata(raw, metadata)

    def guard():
        rows = item.run.get("support_check", {}).get("checks", [])
        if rows and rows[-1].get("state") == "completed":
            raise GatewayError("LLM_CANCELLED")

    item.pipeline.gateway.complete_bounded = complete
    item.guard = guard
    with pytest.raises(GatewayError, match="LLM_CANCELLED"):
        check(item)
    assert len(item.calls) == 1
    assert item.run["trace"][-1]["accounted_tokens"] == 32


@pytest.mark.parametrize(
    "changes",
    [
        dict(input_tokens=4096),
        dict(context_tokens=True),
        dict(context_tokens=1_000_000_001),
        dict(preflight_ms=600_001),
        dict(generation_ms=600_001),
    ],
)
def test_large_model_context_does_not_relax_summary_admission_or_timing(changes):
    metadata = dict(counts(), context_tokens=32768)
    metadata.update(changes)
    with pytest.raises(SummaryError):
        validate_summary_metadata(completion_metadata({}, metadata))


def test_large_model_context_does_not_relax_completed_summary_usage_limit():
    metadata = completion_metadata(
        dict(usage=provider(4096, 1)), dict(counts(), context_tokens=32768)
    )
    with pytest.raises(SummaryError):
        validate_summary_metadata(metadata)
