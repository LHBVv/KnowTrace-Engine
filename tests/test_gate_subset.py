"""#12: the regression subset follows its frozen rule, with no model and no judge call."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("gate_subset", ROOT / "scripts" / "gate_subset.py")
assert spec is not None and spec.loader is not None
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def case(number, split, *types):
    return dict(id=f"q{number:02d}", split=split, question_types=list(types))


def judged_run(strategy, passed):
    """One run whose strict outcome per question is ``passed[question]``."""
    rows = [
        dict(
            key=f"{q}:{strategy}",
            case_id=q,
            strategy=strategy,
            completed=True,
            structure_valid=True,
            evidence_complete=True,
        )
        for q in passed
    ]
    reviews = [dict(row, verifiable=passed[row["case_id"]], uncertain=False) for row in rows]
    return dict(metrics=dict(rows=rows), review=dict(verifiable=dict(rows=reviews)))


def test_each_type_takes_its_two_lowest_numbered_regression_questions():
    cases = [
        case(12, "regression", "fact"),
        case(3, "regression", "fact", "table_value"),
        case(1, "holdout", "fact"),  # holdout never enters
        case(7, "regression", "fact"),
        case(9, "regression", "table_value"),
    ]
    assert gate.by_type(cases) == dict(fact=["q03", "q07"], table_value=["q03", "q09"])


def test_unstable_questions_change_among_repetitions_of_either_strategy():
    regression = {"q01", "q02", "q03"}
    runs = [
        judged_run("fixed", dict(q01=True, q02=True, q03=False, q09=True)),
        judged_run("fixed", dict(q01=True, q02=False, q03=False, q09=False)),
        judged_run("agent", dict(q01=True, q02=True, q03=False)),
        judged_run("agent", dict(q01=False, q02=True, q03=False)),
    ]
    # q09 changes but is not a regression question; q03 fails every time, so it is stable.
    assert gate.unstable(runs, regression) == (["q01", "q02"], dict(agent=2, fixed=2))
    with pytest.raises(SystemExit, match="BASELINE_REPETITIONS_INVALID"):
        gate.unstable(runs[:1] + runs[2:], regression)  # fixed has one repetition only


def test_the_frozen_subset_matches_its_rule_and_the_committed_questions():
    frozen = json.loads((ROOT / "eval" / "public_filings" / "gate-subset.json").read_bytes())
    candidates = json.loads((ROOT / "eval" / "public_filings" / "candidates.json").read_bytes())
    assert frozen["protocol"] == gate.PROTOCOL and frozen["rule"] == gate.RULE
    assert frozen["by_type"] == gate.by_type(candidates["cases"])
    regression = {c["id"] for c in candidates["cases"] if c["split"] == "regression"}
    chosen = {q for ids in frozen["by_type"].values() for q in ids} | set(frozen["unstable"])
    assert frozen["case_ids"] == sorted(chosen, key=gate.number)
    assert set(frozen["case_ids"]) <= regression
