"""Bounded evidence planning; final answer generation remains a separate step."""

import json
import math
import sys
import time
from copy import deepcopy
from dataclasses import dataclass, field

from kb_agent.agents.coverage import FINISH_CHECK_NOTE
from kb_agent.agents.network_tools import NETWORK_ERRORS
from kb_agent.agents.progress import ReadProgress
from kb_agent.agents.tools import ACTION, TOOL_ERRORS
from kb_agent.llm.gateway import ERROR_CODES
from kb_agent.llm.usage import accounted_tokens, accounting_fields
from kb_agent.retrieval.library import LIBRARY_ERRORS

AGENT_ERRORS = {
    "AGENT_INVALID",
    "AGENT_ACTION_INVALID",
    "AGENT_METADATA_INVALID",
    "AGENT_STEP_LIMIT",
    "AGENT_TOKEN_LIMIT",
    "AGENT_TIME_LIMIT",
    "AGENT_HISTORY_LIMIT",
    "AGENT_NO_PROGRESS",
    "AGENT_FINISH_INSUFFICIENT",
    "AGENT_LOOKUP_INCOMPLETE",
    "AGENT_CANCELLED",
    "AGENT_FAILED",
    "AGENT_FALLBACK_FAILED",
    "QA_CANCELLED",
    "QA_TIMEOUT",
    "CONVERSATION_CHANGED",
    "CONVERSATION_CONTEXT_UNAVAILABLE",
}
RECOVERABLE = {
    "AGENT_ACTION_INVALID",
    "AGENT_STEP_LIMIT",
    "AGENT_TOKEN_LIMIT",
    "AGENT_TIME_LIMIT",
    "AGENT_HISTORY_LIMIT",
    "AGENT_NO_PROGRESS",
    "AGENT_FINISH_INSUFFICIENT",
    "AGENT_LOOKUP_INCOMPLETE",
    "LLM_CONTEXT_EXCEEDED",
    "LLM_TOKEN_BUDGET_EXCEEDED",
    "LLM_REQUEST_TOO_LARGE",
    "TOOL_INVALID",
    "TOOL_TARGET_NOT_FOUND",
    "TOOL_SOURCE_LIMIT",
    "TOOL_RESULT_TOO_LARGE",
    "TOOL_BUDGET_EXCEEDED",
}
RETRIEVAL_ERRORS = {
    "RETRIEVAL_FAILED",
    "RETRIEVAL_TIMEOUT",
    "RETRIEVAL_NOT_READY",
    "RETRIEVAL_CANCELLED",
    "QUESTION_TOO_LONG",
}
KNOWN_ERRORS = (
    AGENT_ERRORS
    | TOOL_ERRORS
    | set(ERROR_CODES)
    | LIBRARY_ERRORS
    | RETRIEVAL_ERRORS
    | NETWORK_ERRORS
)
# How a call cut off by the planner's own deadline ends: the model gateway gives up with
# LLM_TIMEOUT, the local tool session with RETRIEVAL_TIMEOUT.
PLANNING_DEADLINE_ERRORS = frozenset({"LLM_TIMEOUT", "RETRIEVAL_TIMEOUT"})


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


class AgentError(ValueError):
    def __init__(self, code, trace=(), process=()):
        if code not in KNOWN_ERRORS:
            raise ValueError("Unknown agent error")
        self.code, self._trace_json = code, _json(trace)
        self._process_json = _json(process)
        super().__init__(code)

    def trace(self):
        return json.loads(self._trace_json)

    def process(self):
        return json.loads(self._process_json)


@dataclass(frozen=True)
class AgentLimits:
    max_steps: int = 8
    max_tokens: int = 12_000
    seconds: float = 120
    output_tokens: int = 256
    max_history_bytes: int = 24 * 1024
    finish_reserve_tokens: int = 1024

    def __post_init__(self):
        if (
            any(
                type(value) is not int or not 1 <= value <= maximum
                for value, maximum in (
                    (self.max_steps, 16),
                    (self.max_tokens, 256 * 1024),
                    (self.output_tokens, 1024),
                    (self.max_history_bytes, 256 * 1024),
                )
            )
            or type(self.finish_reserve_tokens) is not int
            or not 0 <= self.finish_reserve_tokens <= 256 * 1024
            or type(self.seconds) not in (int, float)
            or not 0 < self.seconds <= 600
            or not math.isfinite(self.seconds)
        ):
            raise AgentError("AGENT_INVALID")

    @classmethod
    def from_settings(cls, settings):
        """The engine's allowance: steps, planning tokens and history from settings."""
        return cls(
            max_steps=settings.agent_max_steps,
            max_tokens=settings.agent_planning_tokens,
            max_history_bytes=settings.agent_history_bytes,
        )


class PlanningBudget:
    """One request's planning allowance; optional work cannot restart its clock.

    The final answer keeps its existing separate generation contract. This ledger
    covers planning and any explicitly integrated preparation, including its
    failed preflight steps. Admission reserves input plus maximum output; completed
    calls settle validated provider usage, otherwise retain the full estimate.
    ``reserved_tokens`` is the cumulative charge, kept under its legacy name.
    """

    def __init__(self, limits, *, control=None):
        if not isinstance(limits, AgentLimits):
            raise AgentError("AGENT_INVALID")
        self.limits = limits
        self.owner = control.identifier if control is not None else None
        self.started = time.monotonic()
        self.deadline = self.started + limits.seconds
        if control is not None:
            self.deadline = min(self.deadline, control.deadline)
        self.steps, self.reserved_tokens = 0, 0
        self.loop_started = False

    @property
    def remaining(self):
        return self.limits.max_tokens - self.reserved_tokens

    def begin_step(self):
        if time.monotonic() >= self.deadline:
            raise AgentError("AGENT_TIME_LIMIT")
        if self.steps >= self.limits.max_steps:
            raise AgentError("AGENT_STEP_LIMIT")
        self.steps += 1
        return self.steps

    def reserve(self, cost, call_limit):
        if type(cost) is not int or cost < 1:
            raise AgentError("AGENT_METADATA_INVALID")
        if type(call_limit) is not int or not cost <= call_limit <= self.remaining:
            raise AgentError("AGENT_TOKEN_LIMIT")
        self.reserved_tokens += cost

    def settle(self, metadata, call_limit, *, pending=0):
        """Settle only a completed call; uncertain attempts keep their reservation.

        Provider overages are real usage: record them before stopping, even when
        they exceed the call allowance. Invalid control metadata never authorizes
        a smaller charge or a continuation.
        """
        try:
            fields = accounting_fields(metadata)
            cost = accounted_tokens(metadata)
        except (TypeError, ValueError):
            raise AgentError("AGENT_METADATA_INVALID") from None
        if not fields:
            if pending:
                raise AgentError("AGENT_METADATA_INVALID")
            self.reserve(cost, call_limit)
            return
        if (
            type(call_limit) is not int
            or type(pending) is not int
            or not 0 <= pending <= self.reserved_tokens
            or metadata["input_tokens"] + metadata["output_budget"] > call_limit
            or not 1 <= call_limit <= self.remaining + pending
        ):
            raise AgentError("AGENT_TOKEN_LIMIT")
        self.reserved_tokens += cost - pending
        if cost > call_limit or self.remaining < 0:
            raise AgentError("AGENT_TOKEN_LIMIT")


def planning_budget(limits, control=None):
    """Reuse the same allowance in local and mixed planners; reject cross-owner reuse."""
    value = getattr(control, "planning_budget", None)
    if value is None:
        value = PlanningBudget(limits, control=control)
        if control is not None:
            control.planning_budget = value
    elif (
        type(value) is not PlanningBudget
        or value.owner != control.identifier
        or value.limits != limits
    ):
        raise AgentError("AGENT_INVALID")
    return value


@dataclass(frozen=True)
class AgentOutcome:
    mode: str
    corpus_id: str
    _value_json: str = field(repr=False)
    _trace_json: str = field(repr=False)
    _process_json: str = field(default="[]", repr=False)

    def value(self):
        return json.loads(self._value_json)

    def trace(self):
        """Metadata only: no query, arguments, document text or source path."""
        return json.loads(self._trace_json)

    def process(self):
        """Content-bearing tool audit, separate from anonymous metadata."""
        return json.loads(self._process_json)


def _action(response, *, translate=None, adapter=ACTION):
    return _actions(response, translate=translate, adapter=adapter)[0]


def _actions(response, *, translate=None, adapter=ACTION, limit=1):
    """One action object, or a JSON list of 1 to ``limit`` (#40, native parallel calls).

    A list is only accepted where the planner declares batches; finish is never
    batched. Every item is validated before any of them runs.
    """
    try:
        if type(response) is not dict or type(response.get("choices")) is not list:
            raise ValueError
        choices = response["choices"]
        if len(choices) != 1 or choices[0]["finish_reason"] != "stop":
            raise ValueError
        content = choices[0]["message"]["content"]
        if type(content) is not str or len(content.encode("utf-8")) > 8192 * limit:
            raise ValueError

        def unique(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError
                result[key] = value
            return result

        def reject_constant(_):
            raise ValueError

        raw = json.loads(content, object_pairs_hook=unique, parse_constant=reject_constant)
        if type(raw) is list:
            if limit < 2 or not 1 <= len(raw) <= limit:
                raise ValueError
        else:
            raw = [raw]
        actions = []
        for item in raw:
            if translate is not None:
                item = translate(item)
            # Validate again independently of constrained model decoding.
            action = adapter.validate_json(_json(item), strict=True).model_dump()
            if action["tool"] == "finish" and action["arguments"]["decision"] is None:
                del action["arguments"]["decision"]
            actions.append(action)
        if len(actions) > 1 and any(a["tool"] == "finish" for a in actions):
            raise ValueError
        return actions
    except Exception:
        raise AgentError("AGENT_ACTION_INVALID") from None


# #91 follow-up (11-04): what the planner reads back when it finished on texts it never read.
UNREAD_FINISH_NOTE = (
    "finish只能选本次read_context读过的C编号；搜索结果与预览（L编号）不是证据。"
    "先read_context读要用的位置，再finish选它们的C编号。"
)


CHECKLIST_NOTE = (
    "covered里这些子问还没有选入的已读原文支撑：请继续查读（换查询词或读对应年份、对应公司的原文），"
    "再把相关C编号选入finish；原文确实没有就用source_gap。"
)


def _unread_finish(response, observations):
    """The handles of a ready finish that names texts not read in this request, else None.

    With filtered searches the previews were often on point, and the real planner
    finished right after one search, naming the hits (L3) or contexts it never got (C2).
    """
    try:
        message = response["choices"][0]["message"]
        calls = message.get("tool_calls") or []
        if calls:
            if len(calls) != 1 or calls[0]["function"]["name"] != "finish":
                return None
            arguments = json.loads(calls[0]["function"]["arguments"])
        else:
            raw = json.loads(message["content"])
            if raw.get("tool") != "finish":
                return None
            arguments = raw["arguments"]
        ids = arguments.get("context_ids")
        if arguments.get("decision") not in ("answer_ready", "source_gap") or not (
            type(ids) is list and ids and all(type(i) is str for i in ids)
        ):
            return None
    except Exception:
        return None
    from kb_agent.agents.handles import PlannerHandles

    known = PlannerHandles(observations).reverse["context_id"]
    unread = [i for i in ids if i not in known]
    return unread[:5] or None


class PlannerLoop:
    """Controller over a request-scoped read-only tool session.

    No generation retries. Fallback is one fixed *retrieval* callback, guarded
    by the same corpus. Cancellation, transport uncertainty and permission/
    version changes are terminal. Tools check controls before and after calls;
    a third-party model call keeps its activity reservation until it returns.
    The planner's own time limit is not terminal: running out inside a model or
    tool call abandons that call (never retried) and falls back like running out
    between steps, unless the request is cancelled or past its own deadline.
    """

    def __init__(self, planner, *, limits=None):
        self.planner = planner
        self.limits = limits if limits is not None else AgentLimits()

    def run(
        self,
        question,
        session,
        *,
        fallback=None,
        cancelled=None,
        control=None,
        retain_session=False,
    ):
        outcome = None
        try:
            outcome = self._run(
                question, session, fallback=fallback, cancelled=cancelled, control=control
            )
            return outcome
        finally:
            primary = sys.exception()
            try:
                # Explicit internal ownership transfer only after successful planning.
                # On every failure the loop still closes its session.
                if not (retain_session is True and outcome is not None and primary is None):
                    session.close()
            except Exception as exc:
                code = getattr(exc, "code", "AGENT_FAILED")
                if code not in KNOWN_ERRORS:
                    code = "AGENT_FAILED"
                trace = (
                    primary.trace()
                    if isinstance(primary, AgentError)
                    else outcome.trace()
                    if outcome is not None
                    else []
                )
                trace.append(dict(stage="agent_close", elapsed_ms=0, error_code=code))
                raise AgentError(
                    primary.code if isinstance(primary, AgentError) else code,
                    trace,
                    primary.process()
                    if isinstance(primary, AgentError)
                    else outcome.process()
                    if outcome is not None
                    else [],
                ) from None

    @staticmethod
    def _finish_gaps(question, action, session):
        """Coverage gaps of an answer_ready finish (#64); None without a check or a gap."""
        if action["tool"] != "finish" or action["arguments"].get("decision") != "answer_ready":
            return None
        check = getattr(session, "finish_gaps", None)
        return check(question, action["arguments"]["context_ids"]) if callable(check) else None

    def _run(self, question, session, *, fallback, cancelled, control):
        trace, observations = [], []
        budget = planning_budget(self.limits, control)
        if budget.loop_started:
            raise AgentError("AGENT_INVALID")
        budget.loop_started = True
        process = []
        reads, consecutive_repeats = ReadProgress(), 0
        rechecked = False  # #64: a finish's coverage gaps go back to the planner once.
        unread_noted = False  # #91 follow-up: a finish on unread texts goes back once.
        checklist_noted = False  # #91 follow-up: a finish with uncovered asks goes back once.
        finish_plan = getattr(self.planner, "finish", None)
        # Older injected planners retain their original contract. A capable
        # planner reserves inside the total, including when tiny limits clamp it.
        finishing = callable(finish_plan) and self.limits.finish_reserve_tokens > 0
        finish_reserve = min(self.limits.finish_reserve_tokens, self.limits.max_tokens)
        finish_reason = None
        started, deadline = budget.started, budget.deadline
        cancelled = cancelled if cancelled is not None else lambda: False

        def guard(*, timed=True):
            if control is not None:
                control.check()
            try:
                stopped = cancelled()
                if type(stopped) is not bool or stopped:
                    raise ValueError
            except Exception:
                raise AgentError("AGENT_CANCELLED") from None
            if timed and time.monotonic() >= deadline:
                raise AgentError("AGENT_TIME_LIMIT")
            session.check_current()

        def event(stage, tick, **values):
            trace.append(
                dict(stage=stage, elapsed_ms=round((time.monotonic() - tick) * 1000), **values)
            )

        def planning_time_over():
            """Only the planner's own deadline has passed: no cancel, the request still live."""
            now = time.monotonic()
            if now < deadline:
                return False
            try:
                if control is not None and (control.cancelled() or now >= control.deadline):
                    return False
                return cancelled() is False
            except Exception:
                return False

        try:
            if hasattr(session, "set_control"):
                session.set_control(
                    deadline,
                    cancelled,
                    **({"overall_deadline": control.deadline} if control is not None else {}),
                )
            if (
                type(question) is not str
                or not 1 <= len(question.strip()) <= 1000
                or fallback is not None
                and not callable(fallback)
            ):
                raise AgentError("AGENT_INVALID")
            question = question.strip()
            guard()
            while budget.steps < self.limits.max_steps:
                guard()
                step = budget.begin_step()
                if len(_json(observations).encode("utf-8")) > self.limits.max_history_bytes:
                    raise AgentError("AGENT_HISTORY_LIMIT")
                remaining = budget.remaining
                if remaining <= 0:
                    raise AgentError("AGENT_TOKEN_LIMIT")
                if finishing and finish_reason is None:
                    if step == self.limits.max_steps:
                        finish_reason = "AGENT_STEP_LIMIT"
                    elif remaining <= finish_reserve:
                        finish_reason = "AGENT_TOKEN_LIMIT"
                finish_only = finishing and finish_reason is not None
                call_limit = (
                    remaining if finish_only or not finishing else remaining - finish_reserve
                )
                tick = time.monotonic()
                if control is not None:
                    control.update("agent_plan", step=step)
                phase = dict(phase="finish", reason=finish_reason) if finish_only else {}
                pending, in_flight = 0, False

                def observe(active, call_limit=call_limit):
                    nonlocal pending, in_flight
                    in_flight = active
                    if (
                        active
                        and not pending
                        and getattr(self.planner, "usage_accounting", False) is True
                    ):
                        budget.reserve(call_limit, call_limit)
                        pending = call_limit
                    if control is not None:
                        control.observe_model(active)

                try:
                    response, metadata = (finish_plan if finish_only else self.planner.plan)(
                        question,
                        deepcopy(observations),
                        output_tokens=self.limits.output_tokens,
                        token_limit=call_limit,
                        deadline=deadline,
                        cancelled=cancelled,
                        **(
                            {"observer": observe}
                            if control is not None
                            or getattr(self.planner, "usage_accounting", False) is True
                            else {}
                        ),
                        **(
                            {"memory": control.memory}
                            if getattr(control, "memory", None) is not None
                            else {}
                        ),
                        # #92: a request's own tool profile, only when it brought one.
                        **(
                            {"tools": session.tool_profile}
                            if not finish_only
                            and getattr(session, "tool_profile", None) is not None
                            else {}
                        ),
                    )
                except Exception as exc:
                    # These gateway errors precede the completion POST. One
                    # distinct finish request is safe; lost/uncertain replies
                    # are terminal and never enter this route. The failed
                    # preflight consumes this step but no generation reservation.
                    code = getattr(exc, "code", None)
                    if (
                        finishing
                        and not finish_only
                        and code in {"LLM_CONTEXT_EXCEEDED", "LLM_TOKEN_BUDGET_EXCEEDED"}
                        and not pending
                        and not in_flight
                    ):
                        event("agent_plan", tick, step=step, error_code=code)
                        guard()
                        finish_reason = code
                        continue
                    raise
                if (
                    type(metadata) is not dict
                    or any(
                        type(metadata.get(k)) is not int or metadata[k] < 1
                        for k in ("input_tokens", "output_budget")
                    )
                    or metadata["output_budget"] > self.limits.output_tokens
                ):
                    raise AgentError("AGENT_METADATA_INVALID")
                try:
                    usage = accounting_fields(metadata)
                except (TypeError, ValueError):
                    raise AgentError("AGENT_METADATA_INVALID") from None
                if pending and in_flight:
                    raise AgentError("LLM_RESPONSE_INVALID")
                event(
                    "agent_plan",
                    tick,
                    step=step,
                    input_tokens=metadata["input_tokens"],
                    output_budget=metadata["output_budget"],
                    **usage,
                    **phase,
                )
                budget.settle(metadata, call_limit, pending=pending)
                guard()
                if getattr(control, "memory", None) is not None:
                    control.memory.check()
                    guard()
                restore = getattr(self.planner, "restore_response", None)
                if callable(restore):
                    # Decode model-only aliases after accounting for this POST.
                    # The original action validator and session still recheck it.
                    try:
                        response = restore(response, deepcopy(observations))
                    except AgentError as exc:
                        asks = getattr(exc, "asks", None)
                        if asks and not finish_only:
                            if checklist_noted:
                                raise AgentError("AGENT_LOOKUP_INCOMPLETE") from None
                            # Once, the planner hears which of its own sub-questions no
                            # selected text backs, and goes on looking.
                            checklist_noted = True
                            trace[-1]["finish_check"] = "checklist"
                            observations.append(
                                dict(
                                    action=dict(tool="finish_check", arguments={}),
                                    result=dict(data=dict(uncovered=asks, note=CHECKLIST_NOTE)),
                                )
                            )
                            continue
                        unread = (
                            None
                            if finish_only or unread_noted
                            else _unread_finish(response, observations)
                        )
                        if unread is None:
                            raise
                        # Once, the planner hears that a finish selects read texts only and
                        # goes on; the step and its tokens are spent.
                        unread_noted = True
                        trace[-1]["finish_check"] = "unread"
                        observations.append(
                            dict(
                                action=dict(tool="finish_check", arguments={}),
                                result=dict(data=dict(unread=unread, note=UNREAD_FINISH_NOTE)),
                            )
                        )
                        continue
                # A native planner may run independent calls of one reply in order (#40);
                # each is one tool call of the session's budget, the round one step.
                actions = _actions(
                    response,
                    adapter=getattr(session, "action_adapter", ACTION),
                    limit=1 if finish_only else getattr(self.planner, "parallel_calls", 1),
                )
                if finish_only and actions[0]["tool"] != "finish":
                    raise AgentError("AGENT_ACTION_INVALID")
                plan_event = trace[-1]
                if len(actions) > 1:
                    plan_event["calls"] = len(actions)
                for action in actions:
                    gaps = self._finish_gaps(question, action, session)
                    if gaps:
                        # #64: the selected texts miss a year or company the question
                        # names. Once, the planner gets them back as an observation; again,
                        # or with no round left, planning ends as not looked up in full.
                        final = finish_only or rechecked
                        plan_event["finish_check"] = "incomplete" if final else "retry"
                        process.append(
                            dict(
                                step=step,
                                action=deepcopy(action),
                                finish_check=deepcopy(gaps),
                                elapsed_ms=0,
                            )
                        )
                        if final:
                            raise AgentError("AGENT_LOOKUP_INCOMPLETE")
                        rechecked = True
                        observations.append(
                            dict(
                                action=dict(
                                    tool="finish_check", arguments=deepcopy(action["arguments"])
                                ),
                                result=dict(data=dict(gaps, note=FINISH_CHECK_NOTE)),
                            )
                        )
                        continue
                    tick = time.monotonic()
                    if control is not None:
                        control.update("agent_tool", step=step, tool=action["tool"])
                    entry = dict(step=step, action=deepcopy(action))
                    process.append(entry)
                    try:
                        result = session.execute(action)
                        entry["result"] = deepcopy(result)
                    except Exception as exc:
                        code = getattr(exc, "code", "AGENT_FAILED")
                        entry["error_code"] = code if code in KNOWN_ERRORS else "AGENT_FAILED"
                        raise
                    finally:
                        entry["elapsed_ms"] = round((time.monotonic() - tick) * 1000)
                    event("agent_tool", tick, step=step, tool=action["tool"])
                    guard()
                    if action["tool"] == "finish":
                        decision = action["arguments"].get("decision")
                        if decision is not None:
                            trace[-1]["finish_decision"] = decision
                        if decision == "lookup_incomplete":
                            raise AgentError("AGENT_LOOKUP_INCOMPLETE")
                        if finish_only and result["data"]["status"] == "insufficient":
                            raise AgentError("AGENT_FINISH_INSUFFICIENT")
                        return AgentOutcome(
                            "agent",
                            session.corpus_id,
                            _json(result["data"]),
                            _json(trace),
                            _json(process),
                        )
                    observations.append(dict(action=action, result=result))
                    progress = (
                        reads.observe(result["data"])
                        if action["tool"] in {"read_context", "fetch_page"}
                        and "context" in result["data"]
                        else None
                    )
                    if progress is not None:
                        trace[-1].update(
                            new_read_characters=progress["new_characters"],
                            repeated_read=progress["repeated_range"],
                        )
                    consecutive_repeats = (
                        consecutive_repeats + 1 if progress and progress["repeated_range"] else 0
                    )
                    # The first exact repeat gives the planner one chance to use
                    # existing evidence or navigate elsewhere. A new range, even
                    # a covered narrower selection, is useful and resets this run.
                    if consecutive_repeats >= 2:
                        if finishing:
                            finish_reason = "AGENT_NO_PROGRESS"
                        else:
                            raise AgentError("AGENT_NO_PROGRESS")
            raise AgentError("AGENT_STEP_LIMIT")
        except Exception as exc:
            code = getattr(exc, "code", None)
            if code not in KNOWN_ERRORS:
                code = "AGENT_FAILED"
            stop = dict(error_code=code, reserved_tokens=budget.reserved_tokens)
            if code in PLANNING_DEADLINE_ERRORS and planning_time_over():
                # The planner's time ran out inside a model call, a tool call or between
                # two checks. That call is abandoned, never retried, and planning ends as
                # it does at a step boundary; the trace keeps the code the call ended with.
                stop.update(error_code="AGENT_TIME_LIMIT", interrupted_code=code)
                code = "AGENT_TIME_LIMIT"
            event("agent_stop", started, **stop)
            if code not in RECOVERABLE or fallback is None:
                raise AgentError(code, trace, process) from None
            try:
                if hasattr(session, "prepare_fallback"):
                    session.prepare_fallback()
                # Planning has ended. Existing fixed retrieval owns its own
                # timeout; the expired planner deadline does not reset or retry.
                guard(timed=False)
                session.check_fallback()
                tick = time.monotonic()
                if control is not None:
                    control.update("agent_fallback", reason=code)
                value = fallback(question)
                guard(timed=False)
                session.check_fallback()
                if type(value) is not dict or value.get("corpus_id") != session.corpus_id:
                    raise AgentError("AGENT_FALLBACK_FAILED")
                frozen = _json(value)
                if len(frozen.encode("utf-8")) > 512 * 1024:
                    raise AgentError("AGENT_FALLBACK_FAILED")
                event("agent_fallback", tick, reason=code)
                return AgentOutcome(
                    "fallback", session.corpus_id, frozen, _json(trace), _json(process)
                )
            except Exception as failed:
                reason = getattr(failed, "code", None)
                if reason not in KNOWN_ERRORS:
                    reason = "AGENT_FALLBACK_FAILED"
                event("agent_fallback_failed", started, error_code=reason)
                raise AgentError(reason, trace, process) from None
