"""Judge drift canary: picking stable items and raising the alarm (#119)."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "judge_drift_check", ROOT / "scripts/judge_drift_check.py"
)
drift = importlib.util.module_from_spec(spec)
spec.loader.exec_module(drift)


def item(identifier, expected="supported", mutation=None, kind="assertion"):
    return dict(id=identifier, expected=expected, mutation=mutation, kind=kind, material_sha256="x")


def judged(identifier, verdict):
    return dict(
        id=identifier, verdict=verdict, raw_responses=[dict(model="m", system_fingerprint="f")]
    )


def test_only_items_every_judge_got_right_in_every_pass_are_stable():
    data = dict(items=[item("a"), item("b", "unsupported"), item("c")])
    reports = [
        dict(
            judgments=[
                judged("a", "supported"),
                judged("b", "unsupported"),
                judged("c", "supported"),
            ]
        ),
        dict(
            judgments=[judged("a", "supported"), judged("b", "supported"), judged("c", "unknown")]
        ),
    ]
    assert drift.stable_ids(data, reports) == {"a"}


def test_missing_counts_as_right_on_a_point_that_is_not_supported():
    assert drift.right(item("a", "missing", kind="point"), "missing")
    assert drift.right(item("a", "missing", kind="point"), "unsupported")
    assert not drift.right(item("a", "missing", kind="point"), "supported")


def test_choose_fails_loudly_when_a_stratum_is_short():
    with pytest.raises(ValueError, match="CANARY_SHORT"):
        drift.choose(dict(items=[item("a", mutation="number_digit")]), {"a"})


def data_with(negatives=4, positives=4):
    items = [item(f"n{i}", "unsupported") for i in range(negatives)]
    return dict(items=items + [item(f"p{i}") for i in range(positives)])


def test_a_clean_run_raises_nothing():
    data = data_with()
    report = dict(
        judgments=[judged(i["id"], i["expected"]) for i in data["items"]],
    )
    result = drift.evaluate(data, report, ["m"])
    assert result["alarms"] == []
    assert (result["false_accept"], result["false_reject"]) == (0, 0)


def test_three_false_accepts_raise_the_alarm_and_two_do_not():
    data = data_with()
    two = [judged(f"n{i}", "supported" if i < 2 else "unsupported") for i in range(4)]
    three = [judged(f"n{i}", "supported" if i < 3 else "unsupported") for i in range(4)]
    assert drift.evaluate(data, dict(judgments=two))["alarms"] == []
    assert drift.evaluate(data, dict(judgments=three))["alarms"] == ["false_accept 3"]


def test_a_renamed_model_is_an_alarm_even_with_right_verdicts():
    data = data_with(1, 1)
    report = dict(judgments=[judged(i["id"], i["expected"]) for i in data["items"]])
    assert drift.evaluate(data, report, ["other"])["alarms"] == ["model name changed"]


def test_check_refuses_a_changed_canary(tmp_path):
    canary = tmp_path / "canary.json"
    manifest = tmp_path / "manifest.json"
    canary.write_text(json.dumps(dict(items=[item("a")])), encoding="utf-8")
    manifest.write_text(
        json.dumps(dict(items=[dict(id="a", material_sha256="y")])), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="CANARY_CHANGED"):
        drift.check(canary, manifest, tmp_path)


def test_run_reuses_the_batch_result(tmp_path):
    (tmp_path / "drift.json").write_text(json.dumps(dict(alarms=["x"])), encoding="utf-8")
    assert drift.run("c", "m", "cfg", tmp_path) == 3
