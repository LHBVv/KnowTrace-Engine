"""Agent process metrics from a stored trajectory: synthetic steps, numbers only (#116)."""

from kb_agent.evaluation import process_metrics as metrics


def search(query, positions, tool="keyword_search"):
    hits = [dict(position_id=p) for p in positions]
    return dict(
        action=dict(tool=tool, arguments=dict(query=query)), result=dict(data=dict(hits=hits))
    )


def read(ref, position, context):
    return dict(
        action=dict(tool="read_context", arguments=dict(ref_id=ref)),
        result=dict(data=dict(context=dict(position_id=position, context_id=context))),
    )


def finish(*contexts):
    return dict(
        action=dict(tool="finish", arguments=dict(status="sufficient", context_ids=list(contexts))),
        result=dict(data=dict(status="sufficient")),
    )


def run(steps, *, mode="agent", trace=(), top_up=None):
    return dict(agent_process=steps, trace=list(trace), agent=dict(mode=mode, top_up=top_up))


def process(steps, task="lookup", **changes):
    return metrics.turn_process(run(steps, **changes), task, 10, 1000)


def test_a_clean_lookup_has_no_duplicate_no_idle_and_fits():
    p = process([search("a", ["p1"]), read("r1", "p1", "c1"), finish("c1")])
    assert (p["duplicates"], p["idle"], p["unused_reads"], p["fit"]) == (0, 0, 0, True)
    assert p["steps"] == 3 and p["action_steps"] == 2
    assert metrics.clean(p)


def test_the_same_call_twice_is_a_duplicate_and_brings_nothing_new():
    p = process([search("a", ["p1"]), search("a", ["p1"]), read("r1", "p1", "c1"), finish("c1")])
    assert (p["duplicates"], p["idle"]) == (1, 1)
    assert not metrics.clean(p)


def test_a_different_search_with_only_old_hits_is_idle_not_duplicate():
    p = process([search("a", ["p1"]), search("b", ["p1"]), read("r1", "p1", "c1"), finish("c1")])
    assert (p["duplicates"], p["idle"]) == (0, 1)


def test_reading_a_position_again_is_idle():
    p = process([search("a", ["p1"]), read("r1", "p1", "c1"), read("r2", "p1", "c2"), finish("c1")])
    assert p["idle"] == 1 and p["reads"] == 1


def test_a_read_left_out_of_the_finish_counts_as_unused():
    p = process(
        [
            search("a", ["p1", "p2"]),
            read("r1", "p1", "c1"),
            read("r2", "p2", "c2"),
            finish("c2"),
        ]
    )
    assert p["unused_reads"] == 1


def test_fallback_keeps_its_reason_and_is_never_a_good_process():
    p = process(
        [],
        mode="fallback",
        trace=[dict(stage="agent_fallback", reason="AGENT_ACTION_INVALID")],
    )
    assert p["fallback"] == "AGENT_ACTION_INVALID"
    assert p["fit"] is None
    assert not metrics.clean(p)


def test_tool_fit_by_task():
    one_search = [search("a", ["p1"]), read("r1", "p1", "c1"), finish("c1")]
    two = [search("a", ["p1"]), search("b", ["p2"]), read("r1", "p1", "c1"), finish("c1")]
    each = [search("a", ["p1"], tool="search_each_filing"), finish()]
    relation = [dict(action=dict(tool="relation_lookup", arguments={}), result={}), finish()]
    assert process(one_search, "matrix")["fit"] is False
    assert process(two, "matrix")["fit"] is True
    assert process(each, "matrix")["fit"] is True
    assert process(one_search, "open")["fit"] is False
    assert process(relation, "open")["fit"] is True


def test_budget_shares_use_the_planner_limits():
    trace = [dict(stage="agent_plan", accounted_tokens=200)] * 2
    p = process([finish()], trace=trace)
    assert p["step_share"] == 0.1
    assert p["token_share"] == 0.4


def test_quadrants_separate_process_from_outcome():
    good = process([search("a", ["p1"]), read("r1", "p1", "c1"), finish("c1")])
    bad = process([], mode="fallback")
    rows = [
        dict(process=good, passed=True),
        dict(process=good, passed=False),
        dict(process=bad, passed=True),
    ]
    assert metrics.quadrants(rows) == dict(good_right=1, good_wrong=1, bad_right=1, bad_wrong=0)


def test_summary_counts_top_up_only_on_finished_turns():
    finished = process([search("a", ["p1"]), read("r", "p1", "c"), finish("c")], top_up=3)
    fell_back = process([], mode="fallback")
    s = metrics.summarize(
        [dict(process=finished, passed=True), dict(process=fell_back, passed=False)]
    )
    assert s["autonomous"] == 0.5
    assert s["top_up"] == 3
    assert s["topped_up_turns"] == 1
