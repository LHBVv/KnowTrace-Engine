"""Bounded post-generation claim checks, with private replayable receipts."""

import time
from copy import deepcopy

from kb_agent.grounding.support_check import (
    MAX_SECONDS,
    MAX_TOKENS,
    OUTPUT_TOKENS,
    VERSION,
    SupportError,
    build_support_payload,
    project_support,
    validate_metadata,
)
from kb_agent.llm import calls
from kb_agent.llm.gateway import GatewayError
from kb_agent.llm.usage import accounted_tokens, accounting_fields

CAPACITY = {"LLM_CONTEXT_EXCEEDED", "LLM_TOKEN_BUDGET_EXCEEDED"}


def check_support(pipeline, control, run, answer, *, guard):
    """At most one local call per cited claim; never regenerate the answer.

    This has its own explicit 6-call/120-second/12000-token allowance, inside
    the request's existing deadline. It cannot reopen the Agent planning pool.
    A lost generation reply is terminal and retains the model's activity lease.
    """
    started = time.monotonic()
    deadline = min(started + MAX_SECONDS, getattr(control, "deadline", float("inf")))
    remaining = MAX_TOKENS
    receipt = dict(version=VERSION, checks=[])
    run["support_check"] = receipt
    event = dict(stage="support_check", elapsed_ms=0, calls=0, reserved_tokens=0)
    run["trace"].append(event)
    in_flight = False
    submitted = False
    pending = 0

    def observe(active):
        nonlocal in_flight, submitted, pending, remaining
        if active and not submitted:
            event["calls"] += 1
            submitted = True
            if getattr(pipeline.gateway, "usage_accounting", False) is True:
                pending = limit
                remaining -= pending
                event["reserved_tokens"] += pending
        in_flight = active
        if control is not None:
            control.observe_model(active)

    try:
        for claim in answer["claims"]:
            guard()
            submitted = False
            pending = 0
            limit = min(pipeline.settings.context_tokens, remaining)
            reason = (
                "output_limit"
                if pipeline.settings.max_output_tokens < OUTPUT_TOKENS
                else "time_limit"
                if time.monotonic() >= deadline
                else "budget"
                if limit <= OUTPUT_TOKENS
                else None
            )
            row = dict(state="skipped", reason=reason or "budget")
            receipt["checks"].append(row)
            if reason is not None:
                continue
            payload = build_support_payload(
                claim, run["sent_catalog"], pipeline.settings.model_alias
            )
            row.clear()
            row.update(state="started", payload=deepcopy(payload), token_limit=limit)
            pipeline.store.save(run)  # No new model work without a durable input receipt.
            guard()
            try:
                with calls.model_call(
                    "support_check", pipeline.settings, evidence_ids=claim["evidence_ids"]
                ) as call:
                    response, metadata = pipeline.gateway.complete_bounded(
                        deepcopy(payload),
                        token_limit=limit,
                        deadline=deadline,
                        cancelled=control.cancelled if control is not None else None,
                        observer=observe,
                    )
                    calls.finish(call, response, metadata)
            except GatewayError as exc:
                guard()
                if (
                    not in_flight
                    and not pending
                    and (
                        exc.code in CAPACITY
                        or exc.code == "LLM_TIMEOUT"
                        and time.monotonic() >= deadline
                    )
                ):
                    row.clear()
                    row.update(
                        state="skipped",
                        reason=exc.code if exc.code in CAPACITY else "time_limit",
                    )
                    pipeline.store.save(run)
                    continue
                raise
            if not submitted:
                event["calls"] += 1
            row.update(state="completed", response=deepcopy(response), metadata=deepcopy(metadata))
            # Save complete but malformed replies before checking the contract.
            pipeline.store.save(run)
            if in_flight:
                raise GatewayError("LLM_RESPONSE_INVALID")
            try:
                usage = accounting_fields(metadata)
                if usage:
                    if (
                        metadata["output_budget"] != OUTPUT_TOKENS
                        or metadata["input_tokens"] + OUTPUT_TOKENS > limit
                    ):
                        raise ValueError
                    cost = accounted_tokens(metadata)
                    remaining -= cost - pending
                    event["reserved_tokens"] += cost - pending
                    event["input_tokens_source"] = usage["input_tokens_source"]
                    event["usage_source"] = (
                        "conservative_estimate"
                        if "conservative_estimate"
                        in (event.get("usage_source"), usage["usage_source"])
                        else "provider"
                    )
                    for key in (
                        "usage_prompt_tokens",
                        "usage_completion_tokens",
                        "usage_total_tokens",
                    ):
                        event[key] = event.get(key, 0) + usage[key]
                    pending = 0
                    if cost > limit:
                        raise GatewayError("LLM_TOKEN_BUDGET_EXCEEDED")
                elif pending:
                    raise ValueError
                validate_metadata(metadata, limit)
            except GatewayError:
                raise
            except (SupportError, TypeError, ValueError):
                raise GatewayError("LLM_RESPONSE_INVALID") from None
            if not usage:
                cost = accounted_tokens(metadata)
                remaining -= cost
                event["reserved_tokens"] += cost
            guard()
        result = project_support(
            answer, run["sent_catalog"], receipt, pipeline.settings.model_alias
        )
        guard()
        return result
    finally:
        # An interrupted support call no longer marks the pipeline for a restart (#22 0f).
        if getattr(pipeline.gateway, "usage_accounting", False) is True or "usage_source" in event:
            # Legacy reserved_tokens now names the cumulative amount accounted.
            event["accounted_tokens"] = event["reserved_tokens"]
            if pending:
                event["usage_source"] = "conservative_estimate"
        event["elapsed_ms"] = round((time.monotonic() - started) * 1000)
