"""Process metrics of one agent turn, from its stored trajectory alone (#116).

Everything here is decided by program from what a run already recorded: the steps of
``agent_process``, the stages of ``trace`` and the planner's limits. No model is asked and no
step is given a subjective score. A step is *idle* when it brought nothing new; a call is a
*duplicate* when the same tool ran with the same arguments earlier in the turn.
"""

import json
from collections import Counter

SEARCH_TOOLS = {"keyword_search", "vector_search", "search_each_filing"}
FINISH = "finish"
READ = "read_context"
RELATION = "relation_lookup"


def _tool(step):
    return (step.get("action") or {}).get("tool")


def _arguments(step):
    return (step.get("action") or {}).get("arguments") or {}


def _hits(step):
    data = (step.get("result") or {}).get("data")
    return data.get("hits") or [] if isinstance(data, dict) else []


def _context(step):
    data = (step.get("result") or {}).get("data")
    return data.get("context") if isinstance(data, dict) else None


def _call_key(step):
    return _tool(step), json.dumps(_arguments(step), ensure_ascii=False, sort_keys=True)


def tool_fit(task, tools, distinct_searches):
    """Whether the tools used fit the kind of question, or None when no step ran.

    ``lookup`` needs a search and a read. ``matrix`` (the same thing across companies or
    periods) needs the per-filing search or several different searches. ``open`` (a chain)
    needs the relation tool or several different searches: one search cannot follow a chain.
    """
    if not tools:
        return None
    searched = any(tools[name] for name in SEARCH_TOOLS)
    if task == "lookup":
        return searched and tools[READ] > 0
    if task == "matrix":
        return tools["search_each_filing"] > 0 or distinct_searches >= 2
    if task == "open":
        return tools[RELATION] > 0 or distinct_searches >= 2
    return None


def turn_process(run, task, max_steps, max_tokens):
    """The process numbers of one turn; ``run`` is the stored run record."""
    steps = run.get("agent_process") or []
    trace = run.get("trace") or []
    tools = Counter(_tool(step) for step in steps)
    seen_calls, seen_positions, read_positions = set(), set(), {}
    duplicates = idle = 0
    selected = None
    for step in steps:
        tool = _tool(step)
        if tool == FINISH:
            if (step.get("result") or {}).get("data"):
                selected = set(_arguments(step).get("context_ids") or [])
            continue
        key = _call_key(step)
        duplicates += key in seen_calls
        seen_calls.add(key)
        if tool in SEARCH_TOOLS or tool == RELATION:
            found = {hit.get("position_id") for hit in _hits(step)}
            idle += tool in SEARCH_TOOLS and not found - seen_positions
            seen_positions |= found
        elif tool == READ:
            context = _context(step)
            if context is None:
                idle += 1
            else:
                position = context.get("position_id")
                idle += position in read_positions
                read_positions.setdefault(position, context.get("context_id"))
    distinct_searches = len({_call_key(s) for s in steps if _tool(s) in SEARCH_TOOLS})
    fallback = next((t.get("reason") for t in trace if t.get("stage") == "agent_fallback"), None)
    planned = [t for t in trace if t.get("stage") == "agent_plan"]
    agent = run.get("agent") or {}
    unused = (
        sum(context not in selected for context in read_positions.values())
        if selected is not None
        else None
    )
    action_steps = sum(count for tool, count in tools.items() if tool != FINISH)
    return dict(
        steps=len(steps),
        action_steps=action_steps,
        step_share=len(steps) / max_steps,
        token_share=sum(t.get("accounted_tokens") or 0 for t in planned) / max_tokens,
        tools=dict(tools),
        distinct_searches=distinct_searches,
        duplicates=duplicates,
        idle=idle,
        reads=len(read_positions),
        unused_reads=unused,
        selected=len(selected) if selected is not None else None,
        top_up=agent.get("top_up"),
        finish_checks=sum("finish_check" in step for step in steps),
        mode=agent.get("mode"),
        fallback=fallback,
        fit=tool_fit(task, tools, distinct_searches),
    )


def clean(process):
    """A good process: finished by itself, tools fit, no duplicate and no idle step."""
    return (
        process["mode"] == "agent"
        and process["fit"] is not False
        and not process["duplicates"]
        and not process["idle"]
    )


def _share(part, whole):
    return part / whole if whole else None


def summarize(rows):
    """Aggregate turn rows; each row holds ``process`` and ``passed``."""
    processes = [row["process"] for row in rows]
    n = len(processes)
    action = sum(p["action_steps"] for p in processes)
    reads = sum(p["reads"] for p in processes if p["unused_reads"] is not None)
    fits = [p["fit"] for p in processes if p["fit"] is not None]
    finished = [p for p in processes if p["mode"] == "agent"]
    tools = Counter()
    for process in processes:
        tools.update(process["tools"])
    return dict(
        turns=n,
        pass_rate=_share(sum(row["passed"] for row in rows), n),
        autonomous=_share(len(finished), n),
        steps=_share(sum(p["steps"] for p in processes), n),
        step_share=_share(sum(p["step_share"] for p in processes), n),
        token_share=_share(sum(p["token_share"] for p in processes), n),
        duplicate_rate=_share(sum(p["duplicates"] for p in processes), action),
        idle_rate=_share(sum(p["idle"] for p in processes), action),
        unused_read_rate=_share(
            sum(p["unused_reads"] or 0 for p in processes if p["unused_reads"] is not None), reads
        ),
        fit_rate=_share(sum(fits), len(fits)),
        selected=_share(sum(p["selected"] or 0 for p in finished), len(finished)),
        top_up=_share(sum(p["top_up"] or 0 for p in finished), len(finished)),
        topped_up_turns=_share(sum(bool(p["top_up"]) for p in finished), len(finished)),
        finish_checks=sum(p["finish_checks"] for p in processes),
        tools=dict(tools),
        fallbacks=dict(Counter(p["fallback"] for p in processes if p["mode"] == "fallback")),
    )


def quadrants(rows):
    """Process good or bad against answer right or wrong; the off-diagonal is the point."""
    result = Counter()
    for row in rows:
        result["good" if clean(row["process"]) else "bad", bool(row["passed"])] += 1
    return dict(
        good_right=result["good", True],
        good_wrong=result["good", False],
        bad_right=result["bad", True],
        bad_wrong=result["bad", False],
    )
