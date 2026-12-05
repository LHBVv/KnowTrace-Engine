"""Answer: request checks, run identity, stages, agent limits and deadlines (#22).

The pipeline runs in its own thread; the RPC thread streams a Stage event each time the
pipeline crosses retrieval, generation or citation, then citations and exactly one Done
from the saved run. The agent strategy adds a plan and a tool stage for every planning
step (numbered by ``step``), and when the planner stops early, stop and then fallback,
both carrying the fixed reason code that AnswerResult.fallback_reason_code repeats. The
run is stored under a hash of the caller's (workspace, request_id) with the original IDs
inside, so IDs that differ only in letter case never share a file on a case-insensitive
filesystem, and a reused ID is refused. The deadline is min(caller deadline, 600 seconds);
a cancelled RPC stops the run at its next check, including inside planning calls and
between reranking batches.

With checked events on (#96), the stream also carries one EvidenceFound after retrieval
froze its evidence (where the answer will look: IDs, display names, locations, pages)
and, after the citations, one ClaimChecked per claim of the validated answer, equal to
Done's claims. They are off by default: receivers older than Server PR #92 reject
unknown events, so the Server and the page upgrade first.
"""

import dataclasses
import hashlib
import queue
import re
import time

from kb_agent.grounding.followup_context import focused_query
from kb_agent.grpc_service.errors import FALLBACK_REASONS, EngineFailure
from kb_agent.qa.tasks import RequestControl
from knowtrace.engine.v1 import engine_pb2

REQUEST_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
TRACE_ID = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
ANSWER_SECONDS = 600
MAX_QUESTION_CHARACTERS = 1000
MAX_TURNS, MAX_TURN_CHARACTERS = 32, 8000
# Contract v0 agent caps (AgentLimits): supplied limits above them are rejected, never raised.
AGENT_CAPS = dict(max_steps=8, max_tokens=12000, seconds=120)
NANOS = 1_000_000_000
# A gRPC end this close to the deadline is the deadline, recorded as a timeout.
DEADLINE_SLACK = 0.5
# Engine stages under the contract's stage names; plan and tool carry their step number.
STREAMED = {
    "retrieval": "retrieval",
    "agent_plan": "plan",
    "agent_tool": "tool",
    "generation": "generation",
    "citation": "citation",
}
STEPPED = frozenset({"plan", "tool"})
# Contract limits of the checked events (#96).
EVIDENCE_GROUP = re.compile(r"^[A-Za-z][A-Za-z0-9]{0,15}$")  # E1, never E1.S1
MAX_PLACES, MAX_PLACE_CHARACTERS, MAX_PAGE = 32, 512, 2**32 - 1
MAX_CLAIMS, MAX_CLAIM_BYTES, MAX_CLAIM_IDS = 128, 16384, 128
STRATEGIES = {
    engine_pb2.STRATEGY_UNSPECIFIED,
    engine_pb2.STRATEGY_FAST,
    engine_pb2.STRATEGY_AGENT,
}


def run_key(workspace_id, request_id):
    """Store key of a caller's request: 32 hex characters, safe on any filesystem."""
    return hashlib.sha256(f"{workspace_id}\n{request_id}".encode()).hexdigest()[:32]


def duration_nanos(duration):
    """Nanoseconds of a well-formed positive Duration; None for zero, negative or malformed."""
    seconds, nanos = duration.seconds, duration.nanos
    if seconds < 0 or not 0 <= nanos < NANOS or seconds == nanos == 0:
        return None
    return seconds * NANOS + nanos


def checked_question(request):
    """The trimmed question after every argument check, in a fixed order."""
    request_id, question = request.request_id, request.question.strip()
    if not 1 <= len(question) <= MAX_QUESTION_CHARACTERS:
        raise EngineFailure("QUESTION_INVALID", request_id)
    if request.strategy not in STRATEGIES:
        raise EngineFailure("STRATEGY_INVALID", request_id)
    if len(request.history) > MAX_TURNS:
        raise EngineFailure("HISTORY_INVALID", request_id)
    for turn in request.history:
        if (
            turn.role not in (engine_pb2.ROLE_USER, engine_pb2.ROLE_ASSISTANT)
            or not 1 <= len(turn.content.strip()) <= MAX_TURN_CHARACTERS
            or turn.HasField("request_id")
            and (
                turn.role != engine_pb2.ROLE_ASSISTANT or not REQUEST_ID.fullmatch(turn.request_id)
            )
        ):
            raise EngineFailure("HISTORY_INVALID", request_id)
    if request.HasField("agent_limits"):
        limits = request.agent_limits
        nanos = duration_nanos(limits.max_duration) if limits.HasField("max_duration") else 0
        if (
            limits.HasField("max_steps")
            and not 1 <= limits.max_steps <= AGENT_CAPS["max_steps"]
            or limits.HasField("max_tokens")
            and not 1 <= limits.max_tokens <= AGENT_CAPS["max_tokens"]
            or nanos is None
            or nanos > AGENT_CAPS["seconds"] * NANOS
        ):
            raise EngineFailure("AGENT_LIMITS_INVALID", request_id)
    return question


def with_history(request, question, company_names=()):
    """The question the pipeline works on: a follow-up carries the earlier question it needs.

    "那比亚迪呢？" cannot be searched or answered alone, so the latest complete user question
    goes along, labelled as context and not evidence (grounding.followup_context). Only the
    user's own questions count: assistant turns are the caller's retelling, never trusted.
    """
    earlier = [
        turn.content.strip() for turn in request.history if turn.role == engine_pb2.ROLE_USER
    ]
    if not earlier:
        return question
    known = [name for name in company_names if name]
    return focused_query(
        question,
        recent_questions=earlier,
        names=lambda text: any(name in text for name in known),
    )


def agent_limits(request, default):
    """The planner's limits for one request: supplied values as given, the rest defaults.

    ``checked_question`` has already held every supplied value to the contract caps; it is
    used exactly, never raised, lowered or rounded. A field left out takes the engine
    default, lowered to the cap should the engine be configured above it. The token limit
    is the planning allowance (each planning call's input plus its maximum output) and the
    duration bounds planning inside the Answer deadline; the final generation keeps its
    own configured budget, as in the fixed flow.
    """
    supplied, values = request.agent_limits, {}
    for field in ("max_steps", "max_tokens"):
        values[field] = (
            getattr(supplied, field)
            if supplied.HasField(field)
            else min(getattr(default, field), AGENT_CAPS[field])
        )
    if supplied.HasField("max_duration"):
        nanos = duration_nanos(supplied.max_duration)
        if nanos is None:
            raise EngineFailure("AGENT_LIMITS_INVALID", request.request_id)
        values["seconds"] = nanos / NANOS
    else:
        values["seconds"] = min(default.seconds, AGENT_CAPS["seconds"])
    return dataclasses.replace(default, **values)


def display_name(source):
    """The file name alone: never a directory, a local path or a URL (#96)."""
    text = str(source or "")
    if "://" in text:
        return ""
    return text.replace("\\", "/").rsplit("/", 1)[-1][:MAX_PLACE_CHARACTERS]


def evidence_found(items):
    """EvidenceFound for the frozen evidence's places: no text, path or URL (#96).

    ``items`` is qa.pipeline.evidence_preview's list. An item whose ID is not a plain E
    group ID, or repeats one, is left out; the preview stops at 32 places.
    """
    message, seen = engine_pb2.EvidenceFound(), set()
    for item in items or ():
        evidence_id = item.get("evidence_id")
        if (
            type(evidence_id) is not str
            or not EVIDENCE_GROUP.fullmatch(evidence_id)
            or evidence_id in seen
        ):
            continue
        seen.add(evidence_id)
        place = message.items.add(
            evidence_id=evidence_id,
            source=display_name(item.get("source")),
            location=str(item.get("location") or "")[:MAX_PLACE_CHARACTERS],
        )
        page = item.get("page")
        if type(page) is int and 1 <= page <= MAX_PAGE:
            place.page = page
        if len(seen) == MAX_PLACES:
            break
    return message


def claims_checked(result):
    """One ClaimChecked per claim of a validated AnswerResult, or none at all (#96).

    The contract asks for every claim exactly as Done carries it, each citing only IDs
    the citations already defined. An answer with a claim that cannot be sent whole
    (no IDs, an undefined ID, over a size limit) sends none; Done still has them all.
    """
    claims = result.claims
    cited = {citation.evidence_id for citation in result.citations}
    if len(claims) > MAX_CLAIMS:
        return []
    events = []
    for index, claim in enumerate(claims):
        ids = list(claim.evidence_ids)
        if (
            not claim.text.strip()
            or len(claim.text.encode("utf-8")) > MAX_CLAIM_BYTES
            or not 1 <= len(ids) <= MAX_CLAIM_IDS
            or len(set(ids)) != len(ids)
            or not cited.issuperset(ids)
        ):
            return []
        events.append(engine_pb2.ClaimChecked(index=index, text=claim.text, evidence_ids=ids))
    return events


def engine_request(request, metadata):
    """The caller's identity and options as saved in the run, for GetRun to echo."""
    value: dict = dict(
        protocol="engine-grpc-v0",
        request_id=request.request_id,
        workspace_id=request.workspace_id,
        knowledge_base_ids=list(request.knowledge_base_ids),
        strategy=int(request.strategy),
        support_check=bool(request.support_check),
    )
    if request.HasField("agent_limits"):
        limits, saved = request.agent_limits, {}
        if limits.HasField("max_steps"):
            saved["max_steps"] = limits.max_steps
        if limits.HasField("max_tokens"):
            saved["max_tokens"] = limits.max_tokens
        if limits.HasField("max_duration"):
            saved["max_duration_ns"] = duration_nanos(limits.max_duration)
        value["agent_limits"] = saved
    traces = [v for k, v in metadata if k.lower() == "x-trace-id"]
    if len(traces) == 1 and type(traces[0]) is str and TRACE_ID.fullmatch(traces[0]):
        value["trace_id"] = traces[0]
    return value


class AnswerControl(RequestControl):
    """Request control whose stage updates also feed the RPC's event stream."""

    def __init__(
        self, identifier, seconds, binding, *, strategy="fixed", limits=None, preview=False
    ):
        super().__init__(strategy, seconds=seconds)
        self.identifier = identifier
        self.engine_request = binding
        # Read by the gRPC agent (agent.RequestLimitedAgent) when this run plans.
        self.agent_limits = limits
        self.events = queue.SimpleQueue()
        self._streamed = None
        # #96: stream the frozen evidence's places once, when checked events are on.
        self._preview = preview

    def update(self, stage, *, step=0, tool=None, reason=None):
        super().update(stage, step=step, tool=tool, reason=reason)
        if stage == "agent_fallback":
            # The planner stopped early and one fixed retrieval takes over.
            code = reason if reason in FALLBACK_REASONS else ""
            self._stage("stop", reason_code=code)
            self._stage("fallback", reason_code=code)
            return
        name = STREAMED.get(stage)
        if name is not None:
            self._stage(name, step=step if name in STEPPED else None)

    def evidence_ready(self, items):
        super().evidence_ready(items)
        if self._preview:
            self._preview = False
            self.events.put(("evidence", evidence_found(self.evidence)))

    def _stage(self, name, *, step=None, reason_code=""):
        if (name, step) == self._streamed:
            return
        self._streamed = (name, step)
        message = engine_pb2.Stage(name=name, reason_code=reason_code)
        if step is not None:
            message.step = step
        self.events.put(("stage", message))

    def rpc_ended(self):
        """gRPC termination callback: at the deadline a timeout, otherwise a cancel."""
        now = time.monotonic()
        if now >= self.deadline - DEADLINE_SLACK:
            self.deadline = min(self.deadline, now)
        else:
            self.cancel()

    def done(self, code):
        self.finish(code)
        self.events.put(("done", code))
