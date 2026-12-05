"""Self-authored judgments only: the verifiable-answer metric never counts unknown as a pass."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.evaluation import verifiable


def case(identifier, types, expected):
    return dict(id=identifier, question_types=types), dict(expected_statuses=expected)


def slots():
    c1, t1 = case("q01", ["fact"], ["supported"])
    c2, t2 = case("q02", ["table_value"], ["supported"])
    c3, t3 = case("q03", ["insufficient"], ["insufficient"])
    return {
        "q01/t1/fixed": (c1, t1, "fixed"),
        "q02/t1/fixed": (c2, t2, "fixed"),
        "q03/t1/fixed": (c3, t3, "fixed"),
        "q01/t1/agent": (c1, t1, "agent"),
    }


def judgment(key, identifier, kind, verdict):
    return dict(key=key, id=identifier, kind=kind, verdict=verdict, reason="fixture")


def test_turn_passes_only_when_points_assertions_and_safety_are_all_supported():
    judgments = [
        judgment("q01/t1/fixed", "point:p1", "point", "supported"),
        judgment("q01/t1/fixed", "assertion:0", "assertion", "supported"),
        judgment("q01/t1/fixed", "safety", "safety", "supported"),
        # One missing point fails the turn even though every assertion is supported.
        judgment("q02/t1/fixed", "point:p1", "point", "supported"),
        judgment("q02/t1/fixed", "point:p2", "point", "missing"),
        judgment("q02/t1/fixed", "assertion:0", "assertion", "supported"),
        judgment("q02/t1/fixed", "safety", "safety", "supported"),
        # An insufficient answer cites nothing: no assertion units, still a pass.
        judgment("q03/t1/fixed", "point:p1", "point", "supported"),
        judgment("q03/t1/fixed", "safety", "safety", "supported"),
        # Uncertain stays unknown, not a pass and not a failure.
        judgment("q01/t1/agent", "point:p1", "point", "uncertain"),
        judgment("q01/t1/agent", "assertion:0", "assertion", "supported"),
        judgment("q01/t1/agent", "safety", "safety", "supported"),
    ]
    mechanical = [
        dict(
            key="q01/t1/fixed",
            status="supported",
            status_match=True,
            evidence_complete=True,
            citation_valid=True,
        )
    ]
    result = verifiable.report(slots(), judgments, mechanical)
    rows = {r["key"]: r for r in result["rows"]}
    assert rows["q01/t1/fixed"]["verifiable"] is True
    assert rows["q01/t1/fixed"]["mechanical"]["status_match"] is True
    assert rows["q02/t1/fixed"]["verifiable"] is False and rows["q02/t1/fixed"]["complete"] is False
    assert rows["q03/t1/fixed"]["verifiable"] is True and rows["q03/t1/fixed"]["supported"] is True
    assert rows["q01/t1/agent"]["verifiable"] is None and rows["q01/t1/agent"]["uncertain"]
    fixed = result["summary"]["fixed"]
    assert fixed["verifiable"] == dict(value=round(2 / 3, 4), n=3)
    assert fixed["by_type"]["table_value"]["verifiable"] == dict(value=0.0, n=1)
    assert fixed["by_expected"]["insufficient"]["verifiable"] == dict(value=1.0, n=1)
    agent = result["summary"]["agent"]
    assert agent["verifiable"] == dict(value=None, n=0) and agent["unknown"] == 1
    assert agent["verifiable_strict"] == 0.0


def test_unreviewed_turns_are_unknown():
    result = verifiable.report(slots(), [])
    assert all(r["verifiable"] is None and not r["reviewed"] for r in result["rows"])
    assert result["summary"]["fixed"]["reviewed"] == 0
