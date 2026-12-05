"""The self-authored repeated-window failure separates evidence from efficiency."""

import hashlib
import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_agent_progress import read

from kb_agent.agents.progress import ReadProgress
from kb_agent.agents.tools import ACTION
from kb_agent.evaluation import quality_metrics as metrics
from kb_agent.evaluation import quality_review as review
from kb_agent.evaluation.common import digest

pytest_plugins = ["test_quality_metrics"]


def traced_read(data, step, progress):
    value = progress.observe(data)
    return dict(
        step=step,
        action=dict(
            tool="read_context",
            arguments=dict(
                ref_id="L" + "a" * 32 + "_1",
                start=data["context"]["start"],
                max_chars=len(data["context"]["text"]),
            ),
        ),
        result=dict(data=data),
    ), dict(
        stage="agent_tool",
        step=step,
        tool="read_context",
        new_read_characters=value["new_characters"],
        repeated_read=value["repeated_range"],
    )


def repeated_example(example):
    data, _, raw = deepcopy(example)
    row = raw["cases"][0]
    run = row["run"]
    row["strategy"] = run["qa_mode"] = "agent"
    row["key"] = f"{row['case_id']}/{row['turn_id']}/agent"
    raw["strategies"] = ["agent"]
    source = raw["source_records"][0]
    progress = ReadProgress()
    search = dict(tool="keyword_search", arguments=dict(query=run["question"], top_k=5))
    ACTION.validate_python(search)
    run["agent_process"] = [
        dict(
            step=1,
            action=search,
            result=dict(
                data=dict(
                    hits=[dict(source, ref_id="L" + "a" * 32 + "_1", preview=source["text"])],
                    returned=1,
                )
            ),
        )
    ]
    run["trace"] = []
    for step in range(2, 5):
        context = dict(
            context_id=f"C{'a' * 32}_{step}",
            doc_id=source["doc_id"],
            document_revision=source["document_revision"],
            position_id=source["position_id"],
            text=source["text"],
            start=0,
            end=len(source["text"]),
            truncated=False,
            next_start=None,
            source=dict(
                source_id=source["source_id"],
                location=source["location"],
                source_type="local",
                record_text_sha256=hashlib.sha256(source["text"].encode()).hexdigest(),
            ),
        )
        item, event = traced_read(
            dict(context=context, context_prefix="", prefix_truncated=False), step, progress
        )
        run["agent_process"].append(item)
        run["trace"].append(event)
        ACTION.validate_python(item["action"])
    first = run["agent_process"][1]["result"]["data"]["context"]
    finish = dict(
        tool="finish",
        arguments=dict(
            status="sufficient", decision="answer_ready", context_ids=[first["context_id"]]
        ),
    )
    ACTION.validate_python(finish)
    run["agent_process"].append(
        dict(step=5, action=finish, result=dict(data=dict(contexts=[first], status="sufficient")))
    )
    row["planning_steps"] = 5
    row["run_sha256"] = digest(run)
    row["calls"][0]["key"] = row["key"]
    row["calls"].extend(
        dict(row["calls"][0], phase="readonly_agent_action", schema_valid=True) for _ in range(4)
    )
    row["calls"].append(dict(row["calls"][0], phase="readonly_agent_finish", schema_valid=True))
    raw["dataset_sha256"] = digest(data)
    return data, raw


def test_repeated_target_window_keeps_schema_and_tool_score_separate(example):
    data, raw = repeated_example(example)
    row = raw["cases"][0]
    sources, slots, rows = metrics.observations(
        data, digest(data), dict(raw, dataset_sha256=digest(data))
    )
    case, turn, _ = slots[row["key"]]
    raw["dataset_sha256"] = digest(data)
    raw["local_review"] = dict(
        protocol="quality-review-v1",
        rubric=review.RUBRIC,
        calls=[],
        judgments=[
            dict(
                key=row["key"],
                id=u["id"],
                unit_sha256=u["sha256"],
                run_sha256=row["run_sha256"],
                verdict="supported",
                reason="Synthetic fixture: correct target; efficiency checked separately",
            )
            for u in review.units(case, turn, rows[row["key"]], sources)
        ],
    )
    result = metrics.report(data, digest(data), raw)
    review.apply_review(result, data, digest(data), raw)
    effect = metrics.summarize(result["turns"])["effectiveness"]
    efficiency = metrics.summarize(result["turns"])["efficiency"]["reads"]
    assert effect["tool_schema_valid"]["value"] == effect["tool_accuracy"]["value"] == 1
    assert result["turns"][0]["read_evidence_recall"] == 1
    assert efficiency["successful_reads"] == 3 and efficiency["exact_repeated_reads"] == 2
    assert efficiency["exact_repeat_rate"] == dict(value=0.666667, observed=3, expected=3)
    assert result["human_review"]["status"] == result["acceptance"] == "pending"


def test_zero_new_body_selection_and_changed_prefix_are_not_exact_repeats():
    progress = ReadProgress()
    process, trace = [], []
    values = [read(0, 40, 1), read(10, 20, 2), read(0, 40, 3)]
    values[-1]["context_prefix"] = "另一份自编表头"
    for step, value in enumerate(values, 1):
        item, event = traced_read(value, step, progress)
        process.append(item)
        trace.append(event)
    result = metrics.summarize_reads(
        [
            dict(
                strategy="agent",
                read_efficiency=metrics.read_efficiency(dict(agent_process=process, trace=trace)),
            )
        ]
    )
    assert result["zero_new_body_reads"] == 2 and result["exact_repeated_reads"] == 0
    assert result["new_body_characters"] == 40


def test_missing_or_cancelled_progress_remains_unknown_and_denominators_visible():
    progress = ReadProgress()
    first, event = traced_read(read(0, 10), 1, progress)
    second, _ = traced_read(read(0, 10, 2), 2, progress)
    value = metrics.read_efficiency(dict(agent_process=[first, second], trace=[event]))
    result = metrics.summarize_reads(
        [
            dict(strategy="agent", read_efficiency=value),
            dict(strategy="agent", read_efficiency=None),
        ]
    )
    assert (
        result["successful_reads"] is None
        and result["recorded_successful_reads"] == 2
        and result["observed_reads"] == result["unknown_reads"] == 1
    )
    assert result["exact_repeat_rate"] == dict(value=0, observed=1, expected=2)
    assert result["observed_turns"] == 1 and result["expected_turns"] == 2
    assert result["new_body_characters"] is None and result["known_new_body_characters"] == 10
    assert result["exact_repeated_reads"] is None and result["known_exact_repeated_reads"] == 0
    assert metrics.read_efficiency({}) is None
    assert (
        metrics.summarize_reads([dict(strategy="agent", read_efficiency=dict(reads=[]))])[
            "exact_repeat_rate"
        ]["value"]
        is None
    )


def test_bad_or_ambiguous_trace_cannot_become_a_known_progress_count():
    item, event = traced_read(read(0, 10), 1, ReadProgress())
    bad = [
        dict(event, new_read_characters=True),
        dict(event, repeated_read=1),
        dict(event, new_read_characters=11),
        dict(event, repeated_read=True),
        dict(event, new_read_characters=-1),
    ]
    for damaged in bad:
        with pytest.raises(ValueError):
            metrics.read_efficiency(dict(agent_process=[item], trace=[damaged]))
    with pytest.raises(ValueError):
        metrics.read_efficiency(dict(agent_process=[item], trace=[event, event]))
    with pytest.raises(ValueError):
        metrics.read_efficiency(dict(agent_process=[item, item], trace=[event]))
    for step in (True, 1.0):
        with pytest.raises(ValueError):
            metrics.read_efficiency(dict(agent_process=[item], trace=[dict(event, step=step)]))


def test_unobserved_or_partial_baseline_never_reports_zero_repeat_delta(example):
    data, raw = repeated_example(example)
    after = metrics.report(data, digest(data), raw)
    for missing in ("agent_process", "trace"):
        previous = deepcopy(raw)
        del previous["cases"][0]["run"][missing]
        previous["cases"][0]["run_sha256"] = digest(previous["cases"][0]["run"])
        before = metrics.report(data, digest(data), previous)
        delta = metrics.compare(after, before)["turns"][0]["read_efficiency"]
        assert delta["exact_repeated_reads"] == dict(before=None, after=2, delta=None)
        assert delta["zero_new_body_reads"] == dict(before=None, after=2, delta=None)
        assert delta["new_body_characters"]["delta"] is None


def test_two_reads_of_one_native_round_pair_with_their_own_trace_events():
    # #40: a native round may read twice in one step; each read keeps its own progress.
    progress = ReadProgress()
    first, first_event = traced_read(read(0, 10), 1, progress)
    second, second_event = traced_read(read(0, 10), 1, progress)
    value = metrics.read_efficiency(
        dict(agent_process=[first, second], trace=[first_event, second_event])
    )
    assert [(r["new_body_characters"], r["exact_repeat"]) for r in value["reads"]] == [
        (10, False),
        (0, True),
    ]
