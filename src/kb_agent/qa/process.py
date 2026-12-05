"""Explicit projection for the local, content-bearing question process view."""

from copy import deepcopy

from kb_agent.agents.network_tools import NETWORK_ACTION
from kb_agent.agents.registry import BY_NAME, DATA_TOOLS
from kb_agent.agents.tools import LOCAL_ACTIONS


def pick(value, names):
    return {key: deepcopy(value[key]) for key in names.split() if key in value}


def source(value):
    if value.get("source_type") == "web":
        # Context sources have no display name; derive it only from validated URL.
        return dict(
            source=value["url"],
            location=value["url"],
            **pick(value, "source_type url original_url fetched_at published_at page_truncated"),
        )
    return pick(value, "source_id source location page worksheet cell_range")


def locator(value):
    return pick(
        value,
        "ref_id doc_id document_revision position_id location source match_start match_end "
        "score score_type preview preview_truncated",
    )


def context(value):
    return {
        **pick(
            value,
            "context_id doc_id document_revision position_id chunk_id text start end "
            "truncated next_start",
        ),
        "source": source(value["source"]),
    }


def tool_step(value, *, mixed=False):
    # Local runs may hold the optional calculator (#86), skill (#43) and catalog (#41) steps.
    action = (
        (NETWORK_ACTION if mixed else LOCAL_ACTIONS)
        .validate_python(value["action"])
        .model_dump(exclude_none=True)
    )
    # finish_check (#64): a finish the program sent back, with what it missed.
    step = {**pick(value, "step elapsed_ms error_code finish_check"), "action": action}
    if "result" not in value:
        return step
    data, tool = value["result"]["data"], action["tool"]
    if tool in {"web_search", "fetch_page"} and "error_code" in data:
        result = pick(data, "error_code available failure_stage")
    elif tool == "web_search":
        result = dict(
            hits=[pick(hit, "result_id title url") for hit in data["hits"]],
            returned=data["returned"],
        )
        # Old history did not retain remote leads; never infer a review for it.
        if "unverified_clues" in data:
            result["unverified_clues"] = [
                pick(clue, "clue_id text") for clue in data["unverified_clues"]
            ]
        if "blocked_sources" in data:
            result["blocked_sources"] = [
                pick(item, "host title url") for item in data["blocked_sources"]
            ]
        if "search_diagnostics" in data:
            result["search_diagnostics"] = pick(
                data["search_diagnostics"], "failure_stage dropped_count dropped_bytes"
            )
    elif tool == "review_web":
        result = pick(data, "clue_id verdict")
        if "context" in data:
            result["context"] = context(data["context"])
    elif tool in {"keyword_search", "vector_search", "search_each_filing"}:
        result = {"hits": [locator(hit) for hit in data["hits"]], "returned": data["returned"]}
        if tool == "search_each_filing":
            result.update(pick(data, "company filings filings_total refused"))
    elif tool == "document_outline":
        result = {
            **pick(data, "total next_offset"),
            "positions": [locator(item) for item in data["positions"]],
        }
    elif tool in {"read_context", "fetch_page"}:
        result = {
            **pick(data, "context_prefix prefix_truncated"),
            "context": context(data["context"]),
        }
    elif tool in DATA_TOOLS:
        # #92: the fields its declaration keeps; a skill's built-in text is not repeated.
        result = pick(data, BY_NAME[tool].data)
    else:
        result = {"status": data["status"], "contexts": [context(c) for c in data["contexts"]]}
    if tool == "web_search" and "query" in data:
        result["query"] = data["query"]
    step["result"] = result
    return step


def process_view(run, *, mixed=False):
    """No private paths, model messages, raw model replies or executable URLs."""
    return {
        "version": 1,
        **pick(run, "request_id question state elapsed_ms qa_mode error_code"),
        "mode": run.get("agent", {}).get("mode", run.get("qa_mode", "fixed")),
        "steps": [tool_step(step, mixed=mixed) for step in run.get("agent_process", [])],
        "events": [
            pick(
                event,
                "stage step tool elapsed_ms error_code reason input_tokens output_budget "
                "reserved_tokens input_tokens_source usage_source usage_prompt_tokens "
                "usage_completion_tokens usage_total_tokens accounted_tokens "
                "phase finish_decision repeated_read new_read_characters "
                "omitted_evidence calls",
            )
            for event in run.get("trace", [])
        ],
        "evidence": [
            {**pick(item, "id text start end"), "source": source(item["metadata"])}
            for item in run.get("sent_catalog", [])
        ],
    }
