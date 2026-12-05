"""Frozen run records as contract messages: AnswerResult, Done usage and RunRecord (#22).

Answer's final Done and a later GetRun use the same mapping over the same saved record,
so the two can never disagree. Everything comes from what the run froze: the sent
catalog (every S segment and its offsets), per-segment chunk IDs and record hashes,
the citations resolved from the sent evidence, and the per-call model records. Nothing
is rebuilt from the current index; only ``review_required`` is computed at read time.
An agent run reports the strategy that actually selected its evidence: AGENT when the
planner finished, FAST with the frozen fallback reason when one fixed retrieval took over.
"""

from datetime import datetime, timedelta

from google.protobuf import duration_pb2, timestamp_pb2

from kb_agent.domain.evidence import SourceReference
from kb_agent.grpc_service.errors import FALLBACK_REASONS, answer_code, wire_code
from kb_agent.grpc_service.sources import source_message
from knowtrace.engine.v1 import engine_pb2

PB = engine_pb2
STATUS = {
    "supported": PB.ANSWER_STATUS_SUPPORTED,
    "insufficient": PB.ANSWER_STATUS_INSUFFICIENT,
}
CLAIM_KIND = {"fact": PB.CLAIM_KIND_FACT, "inference": PB.CLAIM_KIND_INFERENCE}
SCOPE = {"source_record": PB.EVIDENCE_SCOPE_RECORD, "chunk": PB.EVIDENCE_SCOPE_CHUNK}
REFERENCE_FIELDS = ("source_id", "source", "location", "page", "worksheet", "cell_range")
# The agent's trace rows under the contract's stage names, as the Answer stream uses them.
TRACE_NAMES = {
    "agent_plan": "plan",
    "agent_tool": "tool",
    "agent_stop": "stop",
    "agent_fallback": "fallback",
}


def generation_call_id(run):
    """The final generation's call_id; v0 binds every citation to it."""
    ids = [c["call_id"] for c in run.get("model_calls", []) if c.get("stage") == "generation"]
    return ids[-1] if ids else ""


def _reference(entry, refs, saved):
    if type(saved.get("source")) is dict:
        return SourceReference(**saved["source"])
    meta = entry["metadata"]
    return SourceReference(
        **{key: meta.get(key) for key in REFERENCE_FIELDS if key != "source"},
        source=meta.get("source", ""),
        record_text_sha256=refs.get("record_text_sha256", ""),
    )


def _anchor(entry, scope):
    anchor = PB.EvidenceAnchor(
        scope=SCOPE.get(scope, PB.EVIDENCE_SCOPE_UNSPECIFIED),
        parent_text_sha256=entry["parent_text_sha256"],
        parent_evidence_id=entry["parent_evidence_id"],
    )
    start, end = entry.get("start"), entry.get("end")
    if type(start) is int and type(end) is int and 0 <= start < end:
        anchor.start, anchor.end = start, end
    return anchor


class FrozenEvidence:
    """Sent segments of one run, addressable by their run-wide E*.S* IDs."""

    def __init__(self, run, documents=None):
        self.documents = documents
        self.entries = {entry["id"]: entry for entry in run.get("sent_catalog", [])}
        self.refs = run.get("evidence_refs", {})
        self.citations = run.get("citations", {})

    def describe(self, evidence_id):
        """(entry, chunk_id, Source, EvidenceAnchor) of one sent segment."""
        entry = self.entries[evidence_id]
        refs = self.refs.get(evidence_id, {})
        saved = self.citations.get(evidence_id, {})
        reference = _reference(entry, refs, saved)
        scope = refs.get("scope") or saved.get("scope")
        return (
            entry,
            refs.get("chunk_id", ""),
            source_message(entry["metadata"], reference, self.documents),
            _anchor(entry, scope),
        )

    def citation(self, evidence_id, call_id, review):
        entry, chunk_id, source, anchor = self.describe(evidence_id)
        return PB.Citation(
            document_id=source.document_id,
            chunk_id=chunk_id,
            evidence_id=evidence_id,
            quote=entry["text"],
            source=source,
            model_call_id=call_id,
            sent_evidence_id=evidence_id,
            anchor=anchor,
            review_required=evidence_id in review,
        )

    def evidence(self, evidence_id):
        entry, chunk_id, source, anchor = self.describe(evidence_id)
        return PB.Evidence(
            evidence_id=evidence_id,
            text=entry["text"],
            chunk_id=chunk_id,
            source=source,
            anchor=anchor,
        )


def strategy_used(run):
    """(actual_strategy, fallback_reason_code) of a completed run, from what it froze."""
    if run.get("qa_mode") != "agent":
        return PB.STRATEGY_FAST, ""
    agent = run.get("agent")
    mode = agent.get("mode") if type(agent) is dict else None
    if mode == "agent":
        return PB.STRATEGY_AGENT, ""
    reasons = [
        row.get("reason")
        for row in run["trace"]
        if type(row) is dict and row.get("stage") == "agent_fallback"
    ]
    if mode != "fallback" or len(reasons) != 1 or reasons[0] not in FALLBACK_REASONS:
        raise ValueError("Agent outcome not recorded")
    return PB.STRATEGY_FAST, reasons[0]


def answer_result(run, review=frozenset(), documents=None):
    """AnswerResult of a completed run; citations in first-cited order, unique by ID."""
    answer, frozen = run["answer"], FrozenEvidence(run, documents)
    strategy, fallback_reason = strategy_used(run)
    result = PB.AnswerResult(
        status=STATUS[answer["status"]],
        missing_info=list(answer["missing_info"]),
        actual_strategy=strategy,
        fallback_reason_code=fallback_reason,
    )
    ordered = []
    for claim in answer["claims"]:
        result.claims.append(
            PB.Claim(
                text=claim["text"],
                kind=CLAIM_KIND[claim["kind"]],
                evidence_ids=list(claim["evidence_ids"]),
            )
        )
        ordered.extend(i for i in claim["evidence_ids"] if i not in ordered)
    call_id = generation_call_id(run)
    result.citations.extend(frozen.citation(i, call_id, review) for i in ordered)
    return result


def usage_message(entry):
    """Provider-reported counts only; anything else is UNSPECIFIED with counts absent."""
    usage = entry.get("usage") or {}
    message = PB.ModelUsage(
        call_id=entry["call_id"],
        provider=entry.get("provider", ""),
        model=entry.get("model", ""),
        stage=entry.get("stage", ""),
    )
    if usage.get("source") == "provider":
        message.input_tokens = usage["input_tokens"]
        message.output_tokens = usage["output_tokens"]
        message.source = PB.USAGE_SOURCE_PROVIDER_REPORTED
    return message


def done(run, result, request_id):
    calls = run.get("model_calls", [])
    message = PB.Done(finish_reason=PB.FINISH_REASON_STOP, result=result, request_id=request_id)
    message.model_usage.extend(usage_message(entry) for entry in calls)
    # Legacy aggregate only when every invocation reported exact counts; never partial.
    if calls and all((entry.get("usage") or {}).get("source") == "provider" for entry in calls):
        message.usage.input_tokens = sum(entry["usage"]["input_tokens"] for entry in calls)
        message.usage.output_tokens = sum(entry["usage"]["output_tokens"] for entry in calls)
    return message


def model_call(entry, frozen):
    message = PB.ModelCall(
        call_id=entry["call_id"], stage=entry.get("stage", ""), usage=usage_message(entry)
    )
    ids = entry.get("evidence_ids")
    if type(ids) is list and all(i in frozen.entries for i in ids):
        message.evidence_captured = True
        message.sent_evidence.extend(frozen.evidence(i) for i in ids)
    if type(entry.get("raw_response")) is str:
        message.raw_response = entry["raw_response"]
    return message


def run_state(run):
    state = run.get("state")
    if state == "started":
        return PB.RUN_STATE_RUNNING
    if state == "completed":
        return PB.RUN_STATE_SUCCEEDED
    code = answer_code(run.get("error_code"))
    if state == "cancelled" or code == "ANSWER_CANCELLED":
        return PB.RUN_STATE_CANCELED
    return PB.RUN_STATE_TIMED_OUT if code == "ANSWER_TIMEOUT" else PB.RUN_STATE_FAILED


def _request(binding, question):
    request = PB.AnswerRequest(
        request_id=binding["request_id"],
        workspace_id=binding["workspace_id"],
        knowledge_base_ids=binding["knowledge_base_ids"],
        question=question,
        strategy=binding["strategy"],
        support_check=binding["support_check"],
    )
    limits = binding.get("agent_limits")
    if type(limits) is dict:
        request.agent_limits.SetInParent()
        if "max_steps" in limits:
            request.agent_limits.max_steps = limits["max_steps"]
        if "max_tokens" in limits:
            request.agent_limits.max_tokens = limits["max_tokens"]
        if "max_duration_ns" in limits:
            request.agent_limits.max_duration.FromNanoseconds(limits["max_duration_ns"])
        elif "max_duration_ms" in limits:  # Saved before #22 step 3 kept nanoseconds.
            request.agent_limits.max_duration.FromMilliseconds(limits["max_duration_ms"])
    return request


def _elapsed(milliseconds):
    duration = duration_pb2.Duration()
    duration.FromMilliseconds(max(0, int(milliseconds)))
    return duration


def run_record(run, review=frozenset(), documents=None):
    """RunRecord of a gRPC run, state and evidence exactly as frozen."""
    binding, frozen = run["engine_request"], FrozenEvidence(run, documents)
    record = PB.RunRecord(
        request_id=binding["request_id"],
        workspace_id=binding["workspace_id"],
        state=run_state(run),
        request=_request(binding, binding.get("question", run.get("question", ""))),
    )
    if run.get("state") == "completed":
        record.result.CopyFrom(answer_result(run, review, documents))
    record.model_calls.extend(model_call(entry, frozen) for entry in run.get("model_calls", []))
    call_id = generation_call_id(run)
    for row in run.get("trace", []):
        name = row.get("stage", "")
        stage = PB.TraceStage(
            name=TRACE_NAMES.get(name, name), elapsed=_elapsed(row.get("elapsed_ms", 0))
        )
        if type(row.get("step")) is int and row["step"] >= 0:
            stage.step = row["step"]
        if stage.name == "generation":
            stage.call_id = call_id
        record.trace.append(stage)
    if run.get("state") in {"failed", "cancelled"}:
        error = PB.EngineError(
            code=wire_code(answer_code(run.get("error_code"))),
            request_id=binding["request_id"],
        )
        record.error.CopyFrom(error)
        record.trace.append(PB.TraceStage(name=run.get("failed_stage", ""), error=error))
    started = datetime.fromisoformat(run["created_at"])
    record.started_at.CopyFrom(_timestamp(started))
    if run.get("state") != "started" and type(run.get("elapsed_ms")) is int:
        finished = started + timedelta(milliseconds=run["elapsed_ms"])
        record.finished_at.CopyFrom(_timestamp(finished))
    return record


def _timestamp(moment):
    stamp = timestamp_pb2.Timestamp()
    stamp.FromDatetime(moment)
    return stamp
