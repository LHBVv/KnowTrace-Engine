"""Token accounting contracts; synthetic replies and no network or real models."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.agents.loop import AgentError, AgentLimits, PlannerLoop, PlanningBudget
from kb_agent.llm.gateway import GatewayError
from kb_agent.llm.usage import (
    ACCOUNTING_FIELDS,
    accounted_tokens,
    accounting_fields,
    completion_metadata,
)
from kb_agent.qa.process import process_view
from kb_agent.qa.tasks import RequestControl


def measured(**changes):
    return dict(input_tokens=10, output_budget=8, context_tokens=100, preflight_ms=1, **changes)


def provider(prompt=5, completion=1):
    return dict(
        usage=dict(
            prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion
        )
    )


def test_provider_usage_is_distinct_from_preflight_and_drops_arbitrary_fields():
    raw = provider()
    raw["usage"]["private"] = "synthetic-provider-detail"
    raw["private"] = "synthetic-response-secret"
    value = completion_metadata(raw, measured(private="synthetic-control-detail"))
    assert value == dict(
        input_tokens=10,
        output_budget=8,
        context_tokens=100,
        preflight_ms=1,
        input_tokens_source="server_tokenizer",
        usage_source="provider",
        usage_prompt_tokens=5,
        usage_completion_tokens=1,
        usage_total_tokens=6,
        accounted_tokens=6,
    )
    assert accounted_tokens(value) == 6
    assert set(accounting_fields(value)) == ACCOUNTING_FIELDS
    assert "synthetic" not in json.dumps(value)


def test_cloud_admission_source_is_explicit_and_zero_reported_usage_is_valid():
    value = completion_metadata(provider(0, 0), measured(input_tokens_source="utf8_upper_bound"))
    assert value["input_tokens_source"] == "utf8_upper_bound"
    assert value["usage_source"] == "provider" and accounted_tokens(value) == 0


@pytest.mark.parametrize(
    "usage",
    [
        None,
        [],
        {},
        dict(prompt_tokens=5, completion_tokens=1),
        dict(prompt_tokens=True, completion_tokens=1, total_tokens=2),
        dict(prompt_tokens=5, completion_tokens=False, total_tokens=5),
        dict(prompt_tokens=5, completion_tokens=1, total_tokens=True),
        dict(prompt_tokens=-1, completion_tokens=1, total_tokens=0),
        dict(prompt_tokens=5, completion_tokens=-1, total_tokens=4),
        dict(prompt_tokens=5, completion_tokens=1, total_tokens=5),
        dict(prompt_tokens="5", completion_tokens=1, total_tokens=6),
        dict(prompt_tokens=5, completion_tokens=1.0, total_tokens=6),
    ],
)
def test_missing_or_malformed_usage_keeps_full_conservative_charge(usage):
    value = completion_metadata(dict(usage=usage), measured())
    assert value["usage_source"] == "conservative_estimate"
    assert value["usage_prompt_tokens"] == 10
    assert value["usage_completion_tokens"] == 8
    assert value["usage_total_tokens"] == accounted_tokens(value) == 18
    assert accounted_tokens(completion_metadata({}, measured())) == 18


@pytest.mark.parametrize(
    "change",
    [
        dict(input_tokens=True),
        dict(input_tokens=0),
        dict(output_budget=-1),
        dict(input_tokens_source="guess"),
    ],
)
def test_bad_admission_metadata_is_rejected(change):
    metadata = measured()
    metadata.update(change)
    with pytest.raises(ValueError):
        completion_metadata(provider(), metadata)


@pytest.mark.parametrize(
    "change",
    [
        dict(accounted_tokens=0),
        dict(usage_total_tokens=True),
        dict(usage_source="unknown"),
        dict(input_tokens_source="bad"),
        dict(usage_source="conservative_estimate"),
        dict(usage_completion_tokens=0),
    ],
)
def test_forged_accounting_never_buys_more_allowance(change):
    value = completion_metadata(provider(), measured())
    value.update(change)
    with pytest.raises(ValueError):
        accounting_fields(value)


def test_partial_new_metadata_is_rejected_but_legacy_fakes_keep_old_charge():
    assert accounted_tokens(measured(private="synthetic")) == 18
    assert accounting_fields(measured()) == {}
    with pytest.raises(ValueError):
        accounting_fields(measured(accounted_tokens=6))


def test_provider_overage_is_charged_before_stopping_not_hidden_as_zero():
    budget = PlanningBudget(AgentLimits(max_tokens=25))
    metadata = completion_metadata(provider(20, 10), measured())
    with pytest.raises(AgentError, match="AGENT_TOKEN_LIMIT"):
        budget.settle(metadata, 25)
    assert budget.reserved_tokens == 30 and budget.remaining == -5


def test_completed_call_settles_pending_upper_bound_only_once():
    budget = PlanningBudget(AgentLimits(max_tokens=100))
    budget.reserve(100, 100)
    budget.settle(completion_metadata(provider(), measured()), 100, pending=100)
    assert budget.reserved_tokens == 6 and budget.remaining == 94
    with pytest.raises(AgentError):
        budget.settle(completion_metadata(provider(), measured()), 100, pending=100)
    assert budget.reserved_tokens == 6


class Session:
    corpus_id = "synthetic-corpus"

    def __init__(self):
        self.actions = []
        self.closed = False

    def check_current(self):
        pass

    def execute(self, action):
        self.actions.append(action)
        return dict(data=dict(status="insufficient", contexts=[]))

    def close(self):
        self.closed = True


class Planner:
    usage_accounting = True

    def __init__(self, *, failure=None, prompt=5, completion=1, unclosed=False):
        self.calls = []
        self.failure = failure
        self.prompt = prompt
        self.completion = completion
        self.unclosed = unclosed

    def plan(self, question, observations, **options):
        self.calls.append(options)
        if self.failure == "preflight":
            raise GatewayError("LLM_TOKEN_BUDGET_EXCEEDED")
        options["observer"](True)
        if self.failure == "transport":
            raise GatewayError("LLM_TIMEOUT")
        if not self.unclosed:
            options["observer"](False)
        action = dict(tool="finish", arguments=dict(status="insufficient", context_ids=[]))
        raw = dict(choices=[dict(finish_reason="stop", message=dict(content=json.dumps(action)))])
        raw.update(provider(self.prompt, self.completion))
        return raw, completion_metadata(raw, measured())


def test_planner_settles_provider_usage_and_exposes_only_safe_counts():
    control, session, planner = RequestControl("agent"), Session(), Planner()
    result = PlannerLoop(planner, limits=AgentLimits(max_tokens=100)).run(
        "synthetic question", session, control=control
    )
    assert control.planning_budget.reserved_tokens == 6 and session.closed
    event = result.trace()[0]
    assert event["input_tokens"] == 10 and event["output_budget"] == 8
    assert event["usage_source"] == "provider" and event["accounted_tokens"] == 6
    visible = process_view(dict(trace=result.trace()))["events"][0]
    assert visible["input_tokens_source"] == "server_tokenizer"
    assert visible["usage_total_tokens"] == visible["accounted_tokens"] == 6


@pytest.mark.parametrize(
    "failure,expected", [("preflight", 0), ("transport", 100), ("unclosed", 100), ("overage", 120)]
)
def test_failed_or_unknown_completion_never_refunds_or_retries(failure, expected):
    control, session = RequestControl("agent"), Session()
    planner = Planner(
        failure=failure,
        unclosed=failure == "unclosed",
        prompt=110 if failure == "overage" else 5,
        completion=10 if failure == "overage" else 1,
    )
    with pytest.raises(AgentError):
        PlannerLoop(planner, limits=AgentLimits(max_tokens=100)).run(
            "synthetic question", session, control=control
        )
    assert control.planning_budget.reserved_tokens == expected
    assert len(planner.calls) == 1 and not session.actions and session.closed


@pytest.mark.parametrize("failure", ["transport", "unclosed"])
def test_direct_planner_without_request_control_still_keeps_unknown_reservation(failure):
    session = Session()
    planner = Planner(failure=failure, unclosed=failure == "unclosed")
    with pytest.raises(AgentError) as caught:
        PlannerLoop(planner, limits=AgentLimits(max_tokens=100)).run("synthetic question", session)
    assert caught.value.trace()[-1]["reserved_tokens"] == 100
    assert len(planner.calls) == 1 and not session.actions and session.closed


def test_next_plan_uses_settled_allowance_without_resetting_steps_or_clock():
    class TwoSteps(Planner):
        def plan(self, question, observations, **options):
            raw, metadata = super().plan(question, observations, **options)
            if len(self.calls) == 1:
                raw["choices"][0]["message"]["content"] = json.dumps(
                    dict(tool="keyword_search", arguments=dict(query="synthetic"))
                )
            return raw, metadata

    control, session, planner = RequestControl("agent"), Session(), TwoSteps()
    PlannerLoop(planner, limits=AgentLimits(max_tokens=30)).run(
        "synthetic question", session, control=control
    )
    assert [call["token_limit"] for call in planner.calls] == [30, 24]
    assert control.planning_budget.reserved_tokens == 12
    assert control.planning_budget.steps == len(session.actions) == 2
    assert planner.calls[0]["deadline"] == planner.calls[1]["deadline"]


def test_small_actual_usage_cannot_bypass_conservative_admission():
    control, session, planner = RequestControl("agent"), Session(), Planner(prompt=0, completion=0)
    with pytest.raises(AgentError, match="AGENT_TOKEN_LIMIT"):
        PlannerLoop(planner, limits=AgentLimits(max_tokens=17)).run(
            "synthetic question", session, control=control
        )
    assert control.planning_budget.reserved_tokens == 17
    assert len(planner.calls) == 1 and not session.actions
