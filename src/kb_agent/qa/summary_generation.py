"""One optional local summary within the existing request's planning allowance."""

import json
import time

from kb_agent.agents.loop import KNOWN_ERRORS, AgentError, planning_budget
from kb_agent.grounding.history_summary import (
    MAX_RECEIPT_BYTES,
    MAX_TOKENS,
    OUTPUT_TOKENS,
    SummaryError,
    build_summary_payload,
    make_summary_receipt,
    validate_summary_metadata,
)
from kb_agent.llm import calls
from kb_agent.llm.gateway import GatewayError
from kb_agent.llm.usage import accounting_fields

CAPACITY = {"LLM_CONTEXT_EXCEEDED", "LLM_TOKEN_BUDGET_EXCEEDED"}


def prepare_summary(pipeline, control, run):
    """Caller selects Agent mode; fixed QA never receives a new generation pool.

    Complete but unusable model selections fall back to existing excerpts. Lost
    replies, cancellation, changed sources and accounting uncertainty are terminal.
    The attempt contains local content and is deliberately excluded from trace.
    """
    control.check()
    if control.summary_attempted:
        raise AgentError("AGENT_INVALID")
    memory = control.memory
    if memory is None or not memory.data["earlier_run_ids"]:
        return
    control.summary_attempted = True
    memory.check()
    budget = planning_budget(pipeline.agent.limits, control)
    if budget.loop_started:
        raise AgentError("AGENT_INVALID")
    started = time.monotonic()
    sources = list(memory.data["earlier_run_ids"])
    attempt = dict(
        version=1,
        state="skipped",
        reason="budget",
        source_run_ids=sources,
        source_sha256={rid: memory.data["consulted_sha256"][rid] for rid in sources},
    )
    run["summary_attempt"] = attempt
    event = dict(stage="memory_summary", elapsed_ms=0)
    pending = 0
    run["trace"].append(event)
    try:
        if pipeline.settings.max_output_tokens < OUTPUT_TOKENS:
            attempt["reason"] = "output_limit"
            return
        reserve = min(budget.limits.finish_reserve_tokens, budget.limits.max_tokens)
        call_limit = min(MAX_TOKENS, pipeline.settings.context_tokens, budget.remaining - reserve)
        if budget.steps + 2 > budget.limits.max_steps or call_limit <= OUTPUT_TOKENS:
            return
        if time.monotonic() >= budget.deadline:
            attempt["reason"] = "time_limit"
            return
        rows = [memory.runs[rid] for rid in memory.data["earlier_run_ids"]]
        payload = build_summary_payload(rows, pipeline.settings.model_alias)
        memory.check()
        step = budget.begin_step()
        control.update("memory_summary", step=step)
        attempt.update(state="started", reason="generation")
        event["step"] = step
        pending = 0

        def observe(active):
            nonlocal pending
            if (
                active
                and not pending
                and getattr(pipeline.gateway, "usage_accounting", False) is True
            ):
                budget.reserve(call_limit, call_limit)
                pending = call_limit
            control.observe_model(active)

        try:
            with calls.model_call("memory_summary", pipeline.settings, evidence_ids=[]) as call:
                raw, metadata = pipeline.gateway.complete_bounded(
                    payload,
                    token_limit=call_limit,
                    deadline=budget.deadline,
                    cancelled=control.cancelled,
                    observer=observe,
                )
                calls.finish(call, raw, metadata)
        except GatewayError as exc:
            if exc.code not in CAPACITY or control.model_uncertain or pending:
                raise
            # Gateway capacity errors occur before its one completion POST.
            control.check()
            memory.check()
            attempt.update(state="skipped", reason=exc.code)
            return
        # Preserve any bounded completed reply before validating its accounting.
        # These bytes remain private even when the gateway metadata is rejected.
        frozen = dict(payload=payload, response=raw, metadata=metadata)
        try:
            candidate = dict(attempt, completed_reply=frozen)
            encoded = json.dumps(candidate, ensure_ascii=False, allow_nan=False).encode("utf-8")
            if len(encoded) <= MAX_RECEIPT_BYTES - 1024:
                attempt["completed_reply"] = json.loads(encoded)["completed_reply"]
        except (TypeError, ValueError, UnicodeError, RecursionError):
            pass
        if type(metadata) is dict:
            attempt["reported_counts"] = {
                key: metadata[key]
                for key in ("input_tokens", "output_budget")
                if type(metadata.get(key)) is int and 0 <= metadata[key] <= 1_000_000_000
            }
        if (
            type(metadata) is not dict
            or type(metadata.get("input_tokens")) is not int
            or metadata["input_tokens"] < 1
            or type(metadata.get("output_budget")) is not int
            or metadata["output_budget"] != OUTPUT_TOKENS
        ):
            raise AgentError("AGENT_METADATA_INVALID")
        try:
            usage = accounting_fields(metadata)
        except (TypeError, ValueError):
            raise AgentError("AGENT_METADATA_INVALID") from None
        if pending and control.model_uncertain:
            raise GatewayError("LLM_RESPONSE_INVALID")
        event.update(input_tokens=metadata["input_tokens"], output_budget=OUTPUT_TOKENS, **usage)
        budget.settle(metadata, call_limit, pending=pending)
        pending = 0
        try:
            validate_summary_metadata(metadata)
        except SummaryError:
            raise AgentError("AGENT_METADATA_INVALID") from None
        if control.model_uncertain:
            raise GatewayError("LLM_RESPONSE_INVALID")
        control.check()
        memory.check()
        if time.monotonic() >= budget.deadline:
            raise AgentError("AGENT_TIME_LIMIT")
        try:
            if "completed_reply" not in attempt:
                raise SummaryError()
            saved = make_summary_receipt(rows, **attempt["completed_reply"])
        except SummaryError:
            attempt.update(state="discarded", reason="invalid_selection")
            return
        if not saved["result"]["turns"]:
            # An abstention must not erase the existing older-question context.
            attempt.update(state="discarded", reason="empty_selection")
            return
        memory.attach_summary(saved)
        run["memory"] = memory.value()
        run["memory_context"] = dict(memory.report)
        # Successful v2 memory already contains the exact reply; avoid duplication.
        attempt.pop("completed_reply", None)
        attempt.update(state="completed", reason="selected")
    except Exception as exc:
        code = getattr(exc, "code", None)
        attempt.update(state="failed", reason=code if code in KNOWN_ERRORS else "QA_FAILED")
        raise
    finally:
        if pending and "usage_source" not in event:
            event.update(usage_source="conservative_estimate", accounted_tokens=pending)
        event.update(
            elapsed_ms=round((time.monotonic() - started) * 1000),
            outcome=attempt["state"],
            reason=attempt["reason"],
            reserved_tokens=budget.reserved_tokens,
        )
