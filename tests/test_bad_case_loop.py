"""Bad-case loop: attribution order and the pool of repeated failures (#13)."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("bad_case_loop", ROOT / "scripts/bad_case_loop.py")
loop = importlib.util.module_from_spec(spec)
spec.loader.exec_module(loop)


def row(verifiable=False, **changes):
    base = dict(
        verifiable=verifiable,
        uncertain=False,
        complete=True,
        supported=True,
        safe=True,
        question_types=["fact"],
        mechanical=dict(status_match=True, evidence_complete=True),
    )
    mechanical = changes.pop("mechanical", {})
    return {**base, **changes, "mechanical": {**base["mechanical"], **mechanical}}


def test_each_failure_lands_in_the_first_layer_that_explains_it():
    assert loop.layer(row(uncertain=True)) == "judge"
    assert loop.layer(row(mechanical=dict(status_match=False))) == "protocol"
    assert loop.layer(row(mechanical=dict(evidence_complete=False, status_match=False))) == (
        "retrieval"
    )
    assert loop.layer(row(complete=False)) == "unused"
    assert loop.layer(row(safe=False)) == "safety"
    assert loop.layer(row(supported=False)) == "conclusion"


def test_a_failure_nothing_explains_is_left_to_the_judge_layer():
    assert loop.layer(row()) == "judge"


def test_the_pool_keeps_repeated_failures_only():
    key = "q1", "t1"
    other = "q2", "t1"
    rounds = dict(
        fixed=[
            {key: row(supported=False), other: row(supported=False)},
            {key: row(supported=False), other: row(verifiable=True)},
            {key: row(verifiable=True), other: row(verifiable=True)},
        ]
    )
    entries = loop.pool(rounds, 2)
    assert [(e["case"], e["layer"], e["arms"]) for e in entries] == [
        ("q1", "conclusion", dict(fixed="2/3"))
    ]


def test_a_case_failing_in_two_arms_is_one_entry_with_the_commoner_layer():
    key = "q1", "t1"
    rounds = dict(
        fixed=[{key: row(complete=False)}, {key: row(complete=False)}],
        agent=[{key: row(supported=False)}, {key: row(complete=False)}],
    )
    entries = loop.pool(rounds, 2)
    assert len(entries) == 1
    assert entries[0]["layer"] == "unused"
    assert entries[0]["layers"] == dict(unused=3, conclusion=1)


def test_review_material_shows_quotes_and_the_absence_note():
    case = dict(
        question="q",
        type="fact",
        answer_points=[
            dict(text="t", support=[[dict(doc="d", page=1, quote="x")]]),
            dict(text="u", support=[]),
        ],
        absence_note="n",
    )
    material = loop.review_material(case)
    assert material["points"][0]["quotes"] == [dict(document="d", page=1, quote="x")]
    assert material["points"][1]["quotes"] == []
    assert material["absence_note"] == "n"
