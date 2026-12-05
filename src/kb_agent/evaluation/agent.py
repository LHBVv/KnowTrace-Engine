"""Offline operational reports from the frozen fixed/Agent comparison driver.

This validates recorded observations, not model semantics or actual billing.
Missing terminal records cannot prove that no model request was attempted.
"""

import hashlib
import json
import math
import re
from datetime import UTC, datetime

from kb_agent.agents.loop import AgentLimits
from kb_agent.evaluation.agent_dataset import expand_materials
from kb_agent.evaluation.common import digest, read_json

PROTOCOL = "agent-operational-v1"
EXPERIMENTS = (
    "source_sha256",
    "planner_prompt_sha256",
    "finish_prompt_sha256",
    "planner_schema_sha256",
    "finish_schema_sha256",
    "final_prompt_sha256",
)
STABLE_FIELDS = (
    "generation_sha256",
    "runtime_assets",
    "retrieval_assets_sha256",
    "embedding_fingerprint",
    "context_tokens",
    "max_output_tokens",
    "embedding_model",
    "rerank_enabled",
    "retrieval_profile",
    "planner",
    "final_temperature",
    "seed",
    "question_seconds",
    "planner_handles",
    "finish_decisions",
)


def require(condition):
    if not condition:
        raise ValueError("AGENT_EVALUATION_INVALID")


def sha(value):
    return type(value) is str and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def integer(value, maximum=1_000_000_000):
    return type(value) is int and 0 <= value <= maximum


def stable_options(identity):
    """Missing historical fields stay unknown; malformed supplied fields are rejected."""
    for key in ("generation_sha256", "retrieval_assets_sha256"):
        if identity.get(key) is not None:
            require(sha(identity[key]))
    assets = identity.get("runtime_assets")
    if assets is not None:
        require(type(assets) is list and 1 <= len(assets) <= 16)
        require(
            all(
                type(item) is list
                and len(item) == 2
                and type(item[0]) is str
                and re.fullmatch(r"[A-Za-z0-9_.-]{1,200}", item[0])
                and sha(item[1])
                for item in assets
            )
        )
        require(len({item[0] for item in assets}) == len(assets))
    for key in ("context_tokens", "max_output_tokens", "seed"):
        if identity.get(key) is not None:
            require(integer(identity[key]) and (key == "seed" or identity[key] > 0))
    if all(identity.get(k) is not None for k in ("context_tokens", "max_output_tokens")):
        require(identity["max_output_tokens"] < identity["context_tokens"])
    for key, maximum in (("final_temperature", 2), ("question_seconds", 600)):
        if identity.get(key) is not None:
            value = identity[key]
            require(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= maximum)
            require(key != "question_seconds" or value > 0)
    if identity.get("rerank_enabled") is not None:
        require(type(identity["rerank_enabled"]) is bool)
    for key in ("embedding_model", "retrieval_profile", "planner_handles", "finish_decisions"):
        if identity.get(key) is not None:
            require(
                type(identity[key]) is str
                and re.fullmatch(r"[a-zA-Z0-9_.:-]{1,100}", identity[key])
            )
    planner = identity.get("planner")
    if planner is not None:
        require(type(planner) is dict and set(planner) == set(vars(AgentLimits())))
        AgentLimits(**planner)
    fingerprint = identity.get("embedding_fingerprint")
    if fingerprint is not None:
        require(
            type(fingerprint) is dict
            and set(fingerprint)
            == {
                "model",
                "revision",
                "dimensions",
                "query_prompt",
                "normalize",
                "chunking",
                "max_tokens",
                "dtype",
                "device",
                "sha256",
            }
        )
        for key in ("model", "revision", "query_prompt", "chunking", "dtype", "device"):
            require(type(fingerprint[key]) is str and len(fingerprint[key]) <= 4096)
            require(key == "query_prompt" or bool(fingerprint[key]))
        require(type(fingerprint["normalize"]) is bool)
        for key in ("dimensions", "max_tokens"):
            require(integer(fingerprint[key]) and fingerprint[key] > 0)
        fields = {key: value for key, value in fingerprint.items() if key != "sha256"}
        require(
            fingerprint["sha256"]
            == hashlib.sha256(
                json.dumps(fields, sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest()
        )
    return {
        key: digest(identity[key]) if identity.get(key) is not None else None
        for key in STABLE_FIELDS
    }


def server_options(args, context_tokens):
    """Ignore only verified asset paths, ephemeral port and random model alias."""
    if args is None:
        return None
    require(type(args) is list and 1 <= len(args) <= 100)
    require(all(type(x) is str and 0 < len(x) <= 4096 for x in args))
    flags = {
        "--offline",
        "--no-op-offload",
        "--no-kv-offload",
        "--jinja",
        "--no-webui",
        "--no-slots",
    }
    values = {
        "--model",
        "-m",
        "--port",
        "--alias",
        "--host",
        "-c",
        "-np",
        "--device",
        "-ngl",
        "--n-cpu-moe",
        "--fit",
        "-b",
        "-ub",
        "--cache-ram",
    }
    result, index, seen = [], 1, set()  # Executable identity is bound by runtime_assets.
    while index < len(args):
        item = args[index]
        key = "--model" if item == "-m" else item
        require(item in flags | values and key not in seen)
        seen.add(key)
        if item in flags:
            result.append(item)
            index += 1
            continue
        require(index + 1 < len(args) and args[index + 1] not in flags | values)
        if item in {"--port", "-c"}:
            value = args[index + 1]
            require(re.fullmatch(r"[0-9]{1,10}", value) is not None)
            require(0 < int(value) <= (65535 if item == "--port" else 1_000_000_000))
            if item == "-c" and context_tokens is not None:
                require(int(value) == context_tokens)
        if item in {"--model", "-m", "--port", "--alias"}:
            result.extend([key, "<run-local>"])
        else:
            result.extend(args[index : index + 2])
        index += 2
    require({"--model", "--alias", "--port", "--host", "-c"} <= seen)
    return digest(result)


def observation(row, case_id, strategy, order, identity, corpus_id):
    require(type(row) is dict)
    require(row.get("case_id") == case_id and row.get("strategy") == strategy)
    require(type(row.get("order_in_pair")) is int and row["order_in_pair"] == order)
    require(row.get("state") in ("completed", "failed", "cancelled"))
    require(integer(row.get("wall_ms")))
    require(type(row.get("request_id")) is str and re.fullmatch(r"[a-f0-9]{32}", row["request_id"]))
    require(type(row.get("requires_restart")) is bool)
    require(row.get("error_code") is None or type(row["error_code"]) is str)
    if row["state"] == "completed":
        require(row["error_code"] is None and not row["requires_restart"])
    elif row["state"] == "cancelled":
        require(row["error_code"] == "QA_CANCELLED")
    else:
        require(
            type(row["error_code"]) is str
            and re.fullmatch(r"[A-Z][A-Z0-9_]{1,80}", row["error_code"])
        )
    available = not any(
        row.get(key) for key in ("record_error", "result_read_error", "identity_error")
    )
    if row["state"] == "completed" and available:
        result = row.get("result")
        require(type(result) is dict and result.get("request_id") == row["request_id"])
        require(result.get("status") in ("supported", "insufficient"))
        require(row.get("corpus_id") == row.get("expected_corpus_id") == corpus_id is not None)
        require(row.get("index_fingerprint") == identity.get("embedding_fingerprint") is not None)
    if available:
        require(row.get("expected_corpus_id") == corpus_id)
        require(row.get("corpus_id") is None or row["corpus_id"] == corpus_id)
        require(row.get("expected_index_fingerprint") == identity.get("embedding_fingerprint"))
        require(
            row.get("index_fingerprint") is None
            or row["index_fingerprint"] == identity.get("embedding_fingerprint")
        )
    trace = row.get("trace")
    require(type(trace) is list and len(trace) <= 1000 and all(type(x) is dict for x in trace))
    plan = [x for x in trace if x.get("stage") == "agent_plan"]
    steps = [x.get("step") for x in plan]
    require(all(integer(step, 16) and step > 0 for step in steps))
    require(steps == sorted(set(steps)))
    if strategy == "fixed":
        require(not any(str(x.get("stage", "")).startswith("agent_") for x in trace))
        require(row.get("agent") is None)
    agent = row.get("agent")
    require(
        agent is None
        or type(agent) is dict
        and agent.get("protocol") == "readonly-agent-v1"
        and agent.get("mode") in ("agent", "fallback")
    )
    if agent is not None and available:
        fallbacks = sum(x.get("stage") == "agent_fallback" for x in trace)
        require(fallbacks == (1 if agent["mode"] == "fallback" else 0))
        require(not any(x.get("stage") == "agent_fallback_failed" for x in trace))
    fallback = agent["mode"] == "fallback" if agent is not None and available else None
    if strategy == "agent" and row["state"] == "completed" and available:
        require(fallback is not None)
    return dict(
        case_id=case_id,
        strategy=strategy,
        recorded_state=row["state"],
        state=row["state"] if available else "unavailable",
        wall_ms=row["wall_ms"],
        fallback=fallback,
        recorded_planning_steps=len(plan) if available else None,
        requires_restart=row["requires_restart"],
        error_code=row["error_code"],
    )


def metrics(rows):
    observed = [r for r in rows if r["state"] != "unrecorded"]
    times = sorted(r["wall_ms"] for r in observed)
    known_fallback = [r["fallback"] for r in observed if r["fallback"] is not None]
    return dict(
        planned=len(rows),
        terminal_records=len(observed),
        unrecorded=len(rows) - len(observed),
        states={
            s: sum(r["state"] == s for r in rows)
            for s in ("completed", "failed", "cancelled", "unavailable")
        },
        completion_rate=sum(r["state"] == "completed" for r in observed) / len(observed)
        if observed
        else None,
        fallback_known=len(known_fallback),
        fallback_count=sum(known_fallback) if known_fallback else None,
        fallback_rate=sum(known_fallback) / len(known_fallback) if known_fallback else None,
        recorded_planning_steps=sum(r["recorded_planning_steps"] or 0 for r in observed)
        if any(r["recorded_planning_steps"] is not None for r in observed)
        else None,
        planning_records_available=sum(r["recorded_planning_steps"] is not None for r in observed),
        wall_ms={
            f"p{p}": times[math.ceil(len(times) * p / 100) - 1] if times else None for p in (50, 95)
        },
        actual_input_tokens=None,
        actual_output_tokens=None,
        model_calls=None,
        web_usage=None,
        tool_validity=None,
        tool_accuracy=None,
        semantic_quality=None,
    )


def replay(materials, dataset_hash, raw):
    data, corpus_hash = expand_materials(materials)
    require(sha(dataset_hash) and type(raw) is dict)
    require(raw.get("dataset_sha256") == dataset_hash)
    require(raw.get("expanded_documents_sha256") == corpus_hash)
    require(
        raw.get("synthetic_only") is True and type(raw.get("rounds")) is int and raw["rounds"] == 1
    )
    require(raw.get("execution") in ("completed", "failed"))
    chosen = raw.get("selected_case_ids")
    require(type(chosen) is list and chosen and all(type(x) is str for x in chosen))
    known = [r["id"] for r in data["cases"]]
    require(chosen == [x for x in known if x in chosen])
    require(raw.get("order") == "alternating within question, question order frozen")
    identity = raw.get("identity", {})
    require(type(identity) is dict)
    options = stable_options(identity)
    options["server_options"] = server_options(
        identity.get("server_args"), identity.get("context_tokens")
    )
    diagnostics = raw.get("planning_diagnostics")
    require(diagnostics is None or type(diagnostics) is bool)
    library = raw.get("library", {})
    require(type(library) is dict)
    rows = raw.get("cases")
    require(type(rows) is list)
    expected = [
        (case_id, strategy, order)
        for index, case_id in enumerate(known)
        if case_id in chosen
        for order, strategy in enumerate(
            ("fixed", "agent") if index % 2 == 0 else ("agent", "fixed"), 1
        )
    ]
    require(len(rows) <= len(expected))
    if raw["execution"] == "completed":
        require(len(rows) == len(expected) and raw.get("frozen_identity_check") == "passed")
    normalized, ids = [], set()
    for index, (case_id, strategy, order) in enumerate(expected):
        if index >= len(rows):
            normalized.append(
                dict(
                    case_id=case_id,
                    strategy=strategy,
                    recorded_state=None,
                    state="unrecorded",
                    wall_ms=None,
                    fallback=None,
                    recorded_planning_steps=None,
                    requires_restart=None,
                    error_code=None,
                )
            )
            continue
        row = rows[index]
        normalized.append(
            observation(row, case_id, strategy, order, identity, library.get("corpus_id"))
        )
        require(row["request_id"] not in ids)
        ids.add(row["request_id"])
    mode = raw.get("evaluation_mode")
    require(mode is None or mode == {"memory": "none", "network": "disabled"})
    variants = {key: identity.get(key) for key in EXPERIMENTS[:-1]}
    require(all(value is None or sha(value) for value in variants.values()))
    final_prompts = [r.get("final_prompt_sha256") for r in rows if r.get("model_call") is not None]
    require(all(sha(value) for value in final_prompts))
    final_prompts = set(final_prompts)
    require(all(sha(value) for value in final_prompts) and len(final_prompts) <= 1)
    variants["final_prompt_sha256"] = next(iter(final_prompts), None)
    cleanup = raw.get("cleanup", {})
    require(type(cleanup) is dict)
    complete = (
        raw["execution"] == "completed"
        and identity.get("generation_and_runtime_verified") is True
        and all(value is not None for value in options.values())
        and all(value is not None for value in variants.values())
        and mode is not None
        and diagnostics is not None
        and all(cleanup.get(k) == "stopped" for k in ("worker", "model", "tasks"))
        and not any(r["state"] == "unavailable" for r in normalized)
        and not any(r["requires_restart"] for r in normalized)
    )
    return dict(
        protocol=PROTOCOL,
        execution="replayed_observations",
        complete_for_comparison=complete,
        identity=dict(
            dataset_sha256=dataset_hash,
            corpus_sha256=corpus_hash,
            selected_case_ids=chosen,
            settings=options,
            mode=mode,
            planning_diagnostics=diagnostics,
        ),
        experiment=variants,
        cleanup={
            key: cleanup.get(key) if cleanup.get(key) in ("stopped", "unconfirmed") else None
            for key in ("worker", "model", "tasks")
        },
        cases=normalized,
        metrics={
            s: metrics([r for r in normalized if r["strategy"] == s]) for s in ("fixed", "agent")
        },
        limitations=[
            "Recorded task completion is not semantic success or business acceptance.",
            "No model, semantic judge or citation reconstruction executed by this report.",
            "Unrecorded slots have unknown execution and cost; they are not zero-use attempts.",
            "Planning steps count recorded trace events only; failed preflight steps may be absent.",
            "Latency includes every recorded terminal outcome; nearest-rank percentiles exclude warmup.",
            "Actual tokens, all model calls and tool quality are uninstrumented, not zero.",
            "Reports are local observations, not cryptographically authenticated execution receipts.",
        ],
    )


def comparison(current, baseline, allowed_changes=()):
    require(
        len(set(allowed_changes)) == len(allowed_changes)
        and set(allowed_changes) <= set(EXPERIMENTS)
    )
    if baseline is None:
        return dict(status="no_baseline")
    changed = [
        key for key in EXPERIMENTS if current["experiment"][key] != baseline["experiment"][key]
    ]
    if (
        not current["complete_for_comparison"]
        or not baseline["complete_for_comparison"]
        or current["identity"] != baseline["identity"]
        or not set(changed) <= set(allowed_changes)
    ):
        return dict(status="incompatible", experiment_changes=changed)
    diffs, regressed = [], []
    for before, after in zip(baseline["cases"], current["cases"], strict=True):
        require((before["case_id"], before["strategy"]) == (after["case_id"], after["strategy"]))
        keys = ("state", "fallback", "wall_ms", "recorded_planning_steps", "requires_restart")
        changes = {k: dict(before=before[k], after=after[k]) for k in keys if before[k] != after[k]}
        key = dict(case_id=after["case_id"], strategy=after["strategy"])
        if changes:
            diffs.append(dict(**key, changes=changes))
        if (
            before["state"] == "completed"
            and after["state"] != "completed"
            or before["fallback"] is False
            and after["fallback"] is True
        ):
            regressed.append(key)
    return dict(
        status="comparable",
        experiment_changes=changed,
        case_differences=diffs,
        operational_regressions=regressed,
    )


def evaluate(args, *, settings, output_root, stream=None, run_id=None):
    materials, dataset_hash = read_json(args.dataset, settings)
    raw, source_hash = read_json(args.responses, settings)
    report = replay(materials, dataset_hash, raw)
    baseline = None
    baseline_hash = None
    if args.baseline:
        original, baseline_hash = read_json(args.baseline, settings)
        baseline = replay(materials, dataset_hash, original)
    report["comparison"] = comparison(report, baseline, args.experiment_variable)
    report.update(source_sha256=source_hash, baseline_sha256=baseline_hash, run_id=run_id)
    folder = output_root / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            dict(
                report=str(folder / "report.json"),
                complete_for_comparison=report["complete_for_comparison"],
                comparison=report["comparison"],
            ),
            ensure_ascii=False,
        ),
        file=stream,
    )
    return int(
        not report["complete_for_comparison"]
        or report["comparison"]["status"] == "incompatible"
        or bool(report["comparison"].get("operational_regressions"))
    )
