"""In-process Answer (agent) and GetRun over a synthetic library; scripted planning replies.

The real planner, planning loop, tool session and pipeline run; only the model gateway is
scripted and the reranker, where one is needed, is a stand-in that only reaches checkpoints.
"""

import json
import sys
import threading
import time
from copy import deepcopy
from pathlib import Path

import grpc
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_grpc_answer import (
    ReportingGateway,
    answer_request,
    assert_still_serving,
    events,
    read_request,
)
from test_grpc_answer import make_engine as make_engine_fixture
from test_grpc_service import WS, auth, failure
from test_library import until
from test_library_qa import checkpoint_reranker
from test_library_qa import library as library_fixture

from kb_agent.agents import loop
from kb_agent.agents.loop import AgentLimits
from kb_agent.config import LocalSettings
from kb_agent.grpc_service.agent import RequestLimitedAgent, engine_agent
from kb_agent.grpc_service.answer import agent_limits, run_key
from kb_agent.grpc_service.errors import FALLBACK_REASONS
from kb_agent.llm import calls as model_calls
from kb_agent.llm.gateway import GatewayError
from kb_agent.llm.usage import completion_metadata
from knowtrace.engine.v1 import engine_pb2

library, make_engine = library_fixture, make_engine_fixture
PB = engine_pb2
AGENT = PB.STRATEGY_AGENT


def reply(tool, **arguments):
    content = json.dumps(dict(tool=tool, arguments=arguments), ensure_ascii=False)
    return dict(choices=[dict(finish_reason="stop", message=dict(content=content))])


# The planner sees short handles (L1 = first hit, C1 = first read window).
SEARCH = reply("keyword_search", query="AX-17 库存")
READ = reply("read_context", ref_id="L1")
FINISH = reply("finish", decision="answer_ready", context_ids=["C1"])
GIVE_UP = reply("finish", decision="lookup_incomplete", context_ids=[])
GARBLED = dict(choices=[dict(finish_reason="stop", message=dict(content="不是 JSON"))])


class AgentGateway(ReportingGateway):
    """Planning calls answer from a script with provider usage; the rest as ReportingGateway."""

    def __init__(self, replies, *, hold=None):
        super().__init__()
        self.replies, self.plans, self.hold = list(replies), [], hold

    def complete_bounded(self, payload, *, observer=None, **control):
        name = payload.get("response_format", {}).get("json_schema", {}).get("name", "")
        if not name.startswith("readonly_agent"):
            return super().complete_bounded(payload, observer=observer, **control)
        self.plans.append(dict(schema=name, **control))
        if observer is not None:
            observer(True)
        if self.hold is not None:
            self.hold(control)
        response = deepcopy(self.replies.pop(0))
        response.update(
            model="planner-model-v1",
            usage=dict(prompt_tokens=30, completion_tokens=6, total_tokens=36),
        )
        metadata = completion_metadata(
            response, dict(input_tokens=30, output_budget=payload["max_tokens"])
        )
        if observer is not None:
            observer(False)
        return response, metadata


def blocking_plan(entered):
    """A planning call that waits like a slow provider until cancelled or out of time."""

    def hold(control):
        entered.set()
        while not control["cancelled"]():
            if time.monotonic() >= control["deadline"]:
                raise GatewayError("LLM_TIMEOUT")
            time.sleep(0.01)
        raise GatewayError("LLM_CANCELLED")

    return hold


def stages(stream):
    return [
        (e.stage.name, e.stage.step if e.stage.HasField("step") else None, e.stage.reason_code)
        for e in stream
        if e.HasField("stage")
    ]


def agent_request(**overrides):
    return answer_request(strategy=AGENT, **overrides)


def limits_message(max_steps=None, max_tokens=None, seconds=None, nanos=0):
    limits = PB.AgentLimits()
    if max_steps is not None:
        limits.max_steps = max_steps
    if max_tokens is not None:
        limits.max_tokens = max_tokens
    if seconds is not None:
        limits.max_duration.seconds, limits.max_duration.nanos = seconds, nanos
    return limits


def stop_code(engine, request_id="ans-1"):
    """Why the planner stopped, as the run froze it."""
    trace = engine.store.load(run_key(WS, request_id))["trace"]
    return next(row["error_code"] for row in trace if row["stage"] == "agent_stop")


def reader(call):
    """Collect a stream's events as they arrive; a cancelled stream just ends."""
    received = []

    def read():
        try:
            for event in call:
                received.append(event)
        except grpc.RpcError:
            pass

    thread = threading.Thread(target=read, daemon=True)
    thread.start()
    return received, thread


def test_agent_answer_streams_its_steps_and_reads_back_through_get_run(make_engine):
    engine = make_engine(AgentGateway([SEARCH, READ, FINISH]), agent=True)
    stream = events(engine.stub, agent_request())
    assert stages(stream) == [
        ("retrieval", None, ""),
        ("plan", 1, ""),
        ("tool", 1, ""),
        ("plan", 2, ""),
        ("tool", 2, ""),
        ("plan", 3, ""),
        ("tool", 3, ""),
        ("generation", None, ""),
        ("citation", None, ""),
    ]
    kinds = [event.WhichOneof("event") for event in stream]
    assert kinds.count("done") == 1 and kinds[-1] == "done" and "delta" not in kinds
    done = stream[-1].done
    result = done.result
    assert result.status == PB.ANSWER_STATUS_SUPPORTED and result.claims
    assert result.actual_strategy == AGENT and result.fallback_reason_code == ""
    streamed = [e.citation for e in stream if e.HasField("citation")]
    assert streamed and streamed == list(result.citations)
    # One ModelUsage per model call, planning included, each with the provider's numbers.
    assert [u.stage for u in done.model_usage] == ["plan", "plan", "plan", "generation"]
    assert len({u.call_id for u in done.model_usage}) == 4
    assert all(u.source == PB.USAGE_SOURCE_PROVIDER_REPORTED for u in done.model_usage)
    assert done.model_usage[0].model == "planner-model-v1"
    assert (done.usage.input_tokens, done.usage.output_tokens) == (3 * 30 + 42, 3 * 6 + 20)
    generation = done.model_usage[-1].call_id
    run = engine.store.load(run_key(WS, "ans-1"))
    catalog = {entry["id"]: entry for entry in run["sent_catalog"]}
    for citation in result.citations:
        # The selected reading window, cited by the final generation call.
        assert citation.model_call_id == generation and citation.quote
        assert citation.quote == catalog[citation.evidence_id]["text"]
        assert citation.anchor.scope == PB.EVIDENCE_SCOPE_RECORD
        assert citation.chunk_id == run["evidence_refs"][citation.evidence_id]["chunk_id"]
    assert run["agent"]["protocol"] == "readonly-agent-v1" and run["agent"]["mode"] == "agent"
    assert run["agent"]["top_up"] == 1
    # This library has no relation store, so that default tool is recorded as unavailable.
    assert run["agent"]["tools"]["unavailable"] == ["relation_lookup"]
    # Planning requests stay in the run (their schemas included) and reading it back,
    # through the pipeline or GetRun, must not trip over them (55cbd6a).
    plans = [call for call in run["model_calls"] if call["stage"] == "plan"]
    assert len(plans) == 3 and all(call["request"]["response_format"] for call in plans)
    assert engine.pipeline.result(run_key(WS, "ans-1"))["status"] == "supported"
    record = engine.stub.GetRun(read_request(), metadata=auth()).run
    assert record.state == PB.RUN_STATE_SUCCEEDED and record.result == result
    assert record.request.strategy == AGENT and not record.request.HasField("agent_limits")
    assert [call.usage for call in record.model_calls] == list(done.model_usage)
    planning = [call for call in record.model_calls if call.stage == "plan"]
    assert all(call.evidence_captured and not call.sent_evidence for call in planning)
    (final,) = [call for call in record.model_calls if call.stage == "generation"]
    assert [e.evidence_id for e in final.sent_evidence] == list(catalog)
    steps = [(s.name, s.step) for s in record.trace if s.name in {"plan", "tool"}]
    assert steps == [("plan", 1), ("tool", 1), ("plan", 2), ("tool", 2), ("plan", 3), ("tool", 3)]
    assert next(s for s in record.trace if s.name == "generation").call_id == generation


@pytest.mark.parametrize(
    ("replies", "reason", "streamed"),
    [
        ([GARBLED], "AGENT_ACTION_INVALID", ["plan"]),
        ([GIVE_UP], "AGENT_LOOKUP_INCOMPLETE", ["plan", "tool"]),
    ],
)
def test_fallback_answers_by_fixed_retrieval_and_names_its_reason(
    make_engine, replies, reason, streamed
):
    engine = make_engine(AgentGateway(replies), agent=True)
    stream = events(engine.stub, agent_request())
    assert stages(stream) == [
        ("retrieval", None, ""),
        *[(name, 1, "") for name in streamed],
        ("stop", None, reason),
        ("fallback", None, reason),
        ("generation", None, ""),
        ("citation", None, ""),
    ]
    result = stream[-1].done.result
    assert result.actual_strategy == PB.STRATEGY_FAST and result.fallback_reason_code == reason
    assert result.status == PB.ANSWER_STATUS_SUPPORTED and result.citations
    assert [u.stage for u in stream[-1].done.model_usage] == ["plan", "generation"]
    run = engine.store.load(run_key(WS, "ans-1"))
    assert run["agent"]["mode"] == "fallback" and "agent_retrieval" not in run
    assert engine.pipeline.result(run_key(WS, "ans-1"))["status"] == "supported"
    record = engine.stub.GetRun(read_request(), metadata=auth()).run
    assert record.result == result and record.request.strategy == AGENT
    names = [s.name for s in record.trace]
    assert names.index("plan") < names.index("stop") < names.index("fallback")
    assert names.index("fallback") < names.index("generation")


@pytest.mark.parametrize(
    ("limits", "schemas", "token_limit", "seconds"),
    [
        # Absent limits: the engine defaults, which equal the contract caps.
        (None, ["readonly_agent_action"] * 3, 12000 - 1024, 120),
        # The caps themselves are allowed.
        (limits_message(8, 12000, 120), ["readonly_agent_action"] * 3, 12000 - 1024, 120),
        # Supplied values are used as given: the third step is the last, finish only.
        (
            limits_message(3, 5000, 45),
            ["readonly_agent_action"] * 2 + ["readonly_agent_finish"],
            5000 - 1024,
            45,
        ),
    ],
)
def test_agent_limits_reach_the_planner(make_engine, limits, schemas, token_limit, seconds):
    gateway = AgentGateway([SEARCH, READ, FINISH])
    engine = make_engine(gateway, agent=True)
    request = agent_request() if limits is None else agent_request(agent_limits=limits)
    started = time.monotonic()
    done = list(engine.stub.Answer(request, metadata=auth(), timeout=300))[-1].done
    assert done.result.actual_strategy == AGENT
    assert [plan["schema"] for plan in gateway.plans] == schemas
    # The first call may use the allowance minus the reserve kept for a finish-only call.
    assert gateway.plans[0]["token_limit"] == token_limit
    assert seconds <= gateway.plans[0]["deadline"] - started <= seconds + 5
    record = engine.stub.GetRun(read_request(), metadata=auth()).run
    assert record.request.HasField("agent_limits") == (limits is not None)
    if limits is not None:
        assert record.request.agent_limits == limits


def test_a_duration_is_kept_to_the_nanosecond_and_bounds_planning(make_engine):
    # The planning call outlives the planner's 0.3 s; the loop sees that at the step boundary.
    gateway = AgentGateway([SEARCH], hold=lambda control: time.sleep(0.6))
    engine = make_engine(gateway, agent=True)
    limits = limits_message(seconds=0, nanos=300_000_123)
    stream = events(engine.stub, agent_request(agent_limits=limits))
    assert ("stop", None, "AGENT_TIME_LIMIT") in stages(stream)
    result = stream[-1].done.result
    assert result.actual_strategy == PB.STRATEGY_FAST
    assert result.fallback_reason_code == "AGENT_TIME_LIMIT"
    assert len(gateway.plans) == 1
    record = engine.stub.GetRun(read_request(), metadata=auth()).run
    assert record.request.agent_limits.max_duration == limits.max_duration


@pytest.mark.parametrize(
    "limits",
    [
        limits_message(max_steps=0),
        limits_message(max_steps=9),
        limits_message(max_tokens=0),
        limits_message(max_tokens=12001),
        limits_message(max_tokens=-5),
        limits_message(seconds=0),  # Present but zero.
        limits_message(seconds=120, nanos=1),  # One nanosecond above the cap.
        limits_message(seconds=-1),
        limits_message(seconds=1, nanos=-1),  # Malformed: mixed signs.
    ],
)
def test_limits_outside_the_caps_are_refused_before_any_work(make_engine, limits):
    engine = make_engine(AgentGateway([SEARCH, READ, FINISH]), agent=True)
    code, detail = failure(lambda: events(engine.stub, agent_request(agent_limits=limits)))
    assert (code, detail.code, detail.request_id) == (
        grpc.StatusCode.INVALID_ARGUMENT,
        "INVALID_ARGUMENT",
        "ans-1",
    )
    assert not engine.gateway.plans and not engine.gateway.calls
    assert not engine.store.exists(run_key(WS, "ans-1"))


def test_agent_with_support_check_reports_every_call(make_engine):
    engine = make_engine(AgentGateway([SEARCH, READ, FINISH]), agent=True)
    done = events(engine.stub, agent_request(support_check=True))[-1].done
    assert [u.stage for u in done.model_usage] == ["plan"] * 3 + ["generation", "support_check"]
    record = engine.stub.GetRun(read_request(), metadata=auth()).run
    assert record.result == done.result
    (check,) = [call for call in record.model_calls if call.stage == "support_check"]
    assert check.evidence_captured and check.sent_evidence


def test_cancel_during_a_planning_call_cancels_the_run(make_engine):
    entered = threading.Event()
    engine = make_engine(AgentGateway([SEARCH], hold=blocking_plan(entered)), agent=True)
    call = engine.stub.Answer(agent_request(), metadata=auth(), timeout=30)
    received, thread = reader(call)
    assert entered.wait(10)
    until(lambda: len(received) == 2)
    call.cancel()
    thread.join(10)
    until(lambda: not engine.pipeline.busy)
    record = engine.stub.GetRun(read_request(), metadata=auth()).run
    assert record.state == PB.RUN_STATE_CANCELED and record.error.code == "REQUEST_CANCELED"
    assert [e.stage.name for e in received] == ["retrieval", "plan"]
    assert stop_code(engine) == "LLM_CANCELLED"  # The planning call itself saw the cancel.
    assert not engine.gateway.calls and not engine.pipeline.recovery_required


def test_caller_deadline_during_planning_is_a_timeout(make_engine):
    engine = make_engine(AgentGateway([SEARCH], hold=blocking_plan(threading.Event())), agent=True)
    with pytest.raises(grpc.RpcError) as info:
        list(engine.stub.Answer(agent_request(), metadata=auth(), timeout=1.5))
    assert info.value.code() == grpc.StatusCode.DEADLINE_EXCEEDED
    until(lambda: not engine.pipeline.busy)
    record = engine.stub.GetRun(read_request(), metadata=auth()).run
    assert record.state == PB.RUN_STATE_TIMED_OUT and record.error.code == "DEADLINE_EXCEEDED"
    assert stop_code(engine) == "LLM_TIMEOUT"  # The caller's deadline reached the call.
    assert not engine.gateway.calls and not engine.pipeline.recovery_required


def test_cancel_reaches_the_rerank_checkpoints_of_the_fallback_retrieval(make_engine):
    entered, stopped = threading.Event(), []
    reranker = checkpoint_reranker(entered, stopped)
    engine = make_engine(AgentGateway([GARBLED]), agent=True, reranker=reranker)
    call = engine.stub.Answer(agent_request(), metadata=auth(), timeout=30)
    received, thread = reader(call)
    assert entered.wait(10)
    until(lambda: len(received) == 4)
    call.cancel()
    thread.join(10)
    until(lambda: not engine.pipeline.busy)
    assert stopped == ["RETRIEVAL_CANCELLED"]
    assert [e.stage.name for e in received] == ["retrieval", "plan", "stop", "fallback"]
    record = engine.stub.GetRun(read_request(), metadata=auth()).run
    assert record.state == PB.RUN_STATE_CANCELED and record.error.code == "REQUEST_CANCELED"
    assert not engine.gateway.calls
    assert_still_serving(engine)


def until_planning_deadline(control):
    """A planning call still running at the planner's deadline: sent, then given up."""
    model_calls.mark_submitted()  # As the transport records a request that went out.
    while time.monotonic() < control["deadline"] and not control["cancelled"]():
        time.sleep(0.01)
    raise GatewayError("LLM_TIMEOUT")


def test_planner_time_running_out_inside_a_planning_call_falls_back(make_engine):
    """The planner's own limit is AGENT_TIME_LIMIT, not a failure."""
    gateway = AgentGateway([SEARCH], hold=until_planning_deadline)
    engine = make_engine(gateway, agent=True)
    limits = limits_message(seconds=0, nanos=400_000_000)
    stream = events(engine.stub, agent_request(agent_limits=limits))
    assert stages(stream) == [
        ("retrieval", None, ""),
        ("plan", 1, ""),
        ("stop", None, "AGENT_TIME_LIMIT"),
        ("fallback", None, "AGENT_TIME_LIMIT"),
        ("generation", None, ""),
        ("citation", None, ""),
    ]
    done = stream[-1].done
    assert done.result.actual_strategy == PB.STRATEGY_FAST and done.result.citations
    assert done.result.fallback_reason_code == "AGENT_TIME_LIMIT"
    # The abandoned call went out and was never answered: kept, usage unknown, not retried.
    plan, generation = done.model_usage
    assert (plan.stage, plan.source, generation.stage) == (
        "plan",
        PB.USAGE_SOURCE_UNSPECIFIED,
        "generation",
    )
    assert not plan.HasField("input_tokens") and not done.HasField("usage")
    assert len(gateway.plans) == 1
    trace = engine.store.load(run_key(WS, "ans-1"))["trace"]
    stop = next(row for row in trace if row["stage"] == "agent_stop")
    assert (stop["error_code"], stop["interrupted_code"]) == ("AGENT_TIME_LIMIT", "LLM_TIMEOUT")
    record = engine.stub.GetRun(read_request(), metadata=auth()).run
    assert record.state == PB.RUN_STATE_SUCCEEDED and record.result == done.result
    (abandoned,) = [call for call in record.model_calls if call.stage == "plan"]
    assert abandoned.usage == plan and not abandoned.HasField("raw_response")


def test_planner_time_running_out_inside_a_tool_call_falls_back(make_engine, library, monkeypatch):
    _, embedding, _, _ = library
    encode, slowed = embedding.encode_query, []

    def slow_first_query(query):
        if not slowed:  # The planner's search; the fallback's own query runs at once.
            slowed.append(query)
            time.sleep(0.8)
        return encode(query)

    engine = make_engine(AgentGateway([reply("vector_search", query="AX-17 库存")]), agent=True)
    monkeypatch.setattr(embedding, "encode_query", slow_first_query)
    limits = limits_message(seconds=0, nanos=300_000_000)
    stream = events(engine.stub, agent_request(agent_limits=limits))
    assert stages(stream) == [
        ("retrieval", None, ""),
        ("plan", 1, ""),
        ("tool", 1, ""),
        ("stop", None, "AGENT_TIME_LIMIT"),
        ("fallback", None, "AGENT_TIME_LIMIT"),
        ("generation", None, ""),
        ("citation", None, ""),
    ]
    result = stream[-1].done.result
    assert result.actual_strategy == PB.STRATEGY_FAST and result.citations
    assert result.fallback_reason_code == "AGENT_TIME_LIMIT" and slowed
    trace = engine.store.load(run_key(WS, "ans-1"))["trace"]
    stop = next(row for row in trace if row["stage"] == "agent_stop")
    assert stop["interrupted_code"] == "RETRIEVAL_TIMEOUT"


def test_request_deadline_inside_the_fallback_reranking_is_a_timeout_and_keeps_serving(
    make_engine,
):
    """The planner's time ran out, then the request's own deadline ended the fallback."""
    entered, stopped = threading.Event(), []
    reranker = checkpoint_reranker(entered, stopped)
    gateway = AgentGateway([SEARCH], hold=until_planning_deadline)
    engine = make_engine(gateway, agent=True, reranker=reranker)
    limits = limits_message(seconds=0, nanos=300_000_000)
    call = engine.stub.Answer(agent_request(agent_limits=limits), metadata=auth(), timeout=2)
    received, thread = reader(call)
    thread.join(15)
    assert call.code() == grpc.StatusCode.DEADLINE_EXCEEDED
    assert stages(received) == [
        ("retrieval", None, ""),
        ("plan", 1, ""),
        ("stop", None, "AGENT_TIME_LIMIT"),
        ("fallback", None, "AGENT_TIME_LIMIT"),
    ]
    until(lambda: not engine.pipeline.busy)
    assert stopped == ["RETRIEVAL_TIMEOUT"]
    record = engine.stub.GetRun(read_request(), metadata=auth()).run
    assert record.state == PB.RUN_STATE_TIMED_OUT and record.error.code == "DEADLINE_EXCEEDED"
    assert not engine.gateway.calls
    assert_still_serving(engine)


def test_wire_fallback_reasons_are_the_loop_recoverable_codes():
    assert FALLBACK_REASONS == loop.RECOVERABLE


def test_absent_limit_fields_take_engine_defaults_lowered_to_the_caps():
    roomy = AgentLimits(max_steps=12, max_tokens=20000, seconds=300, output_tokens=200)
    effective = agent_limits(PB.AnswerRequest(), roomy)
    assert (effective.max_steps, effective.max_tokens, effective.seconds) == (8, 12000, 120)
    assert effective.output_tokens == 200  # Fields outside the contract keep the engine's.
    supplied = PB.AnswerRequest(agent_limits=limits_message(2, 100, 1, 500_000_000))
    effective = agent_limits(supplied, AgentLimits())
    assert (effective.max_steps, effective.max_tokens, effective.seconds) == (2, 100, 1.5)


def test_the_service_agent_follows_the_retrieval_profile(tmp_path):
    gateway = ReportingGateway()
    assert (
        engine_agent(LocalSettings(data_dir=tmp_path, retrieval_profile="legacy-small"), gateway)
        is None
    )
    settings = LocalSettings(data_dir=tmp_path)
    agent = engine_agent(settings, gateway)
    assert isinstance(agent, RequestLimitedAgent)
    assert agent.limits == AgentLimits.from_settings(settings)
    assert agent.planner.gateway is gateway
