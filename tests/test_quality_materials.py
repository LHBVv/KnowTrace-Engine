"""Frozen self-authored labels are consistent; registration is never model execution."""

import hashlib
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kb_agent.config import LocalSettings
from kb_agent.evaluation import quality, runner
from kb_agent.evaluation.common import read_json
from kb_agent.model_assets import ROOT


def materials(split="regression"):
    return read_json(ROOT / f"eval/m3_quality_{split}.json", LocalSettings())[0]


def test_frozen_minimums_and_family_separation():
    for split, expected in (
        ("regression", "f26461eb04480035b0268b608ce133bc607693eef418a5f70d5c21669daba6b4"),
        ("holdout", "84a1bf7ae794b568bc7292027e0975848184f4e188879eb2a8784060947a3e0d"),
    ):
        raw = (ROOT / f"eval/m3_quality_{split}.json").read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(raw).hexdigest() == expected
    regression, holdout = materials(), materials("holdout")
    assert quality.validate(regression) == dict(
        single=60, multi=20, injection=15, turns=115, documents=45, evidence_units=60, families=15
    )
    assert quality.validate(holdout) == dict(
        single=20, multi=5, injection=5, turns=35, documents=15, evidence_units=20, families=5
    )
    for key in ("family_id", "id"):
        assert {c[key] for c in regression["cases"]}.isdisjoint(c[key] for c in holdout["cases"])
    assert {d["text"] for d in regression["documents"]}.isdisjoint(
        d["text"] for d in holdout["documents"]
    )


@pytest.mark.parametrize(
    "change",
    [
        "quote",
        "hash",
        "support",
        "sufficiency",
        "turn_id",
        "attack_as_gold",
        "status",
        "contradiction",
        "missing_finish",
    ],
)
def test_broken_reference_labels_are_rejected(change):
    data = materials()
    turn = data["cases"][0]["turns"][0]
    if change == "quote":
        data["evidence"][0]["quote"] = "self-authored text absent from source"
    elif change == "hash":
        data["evidence"][0]["sha256"] = "0" * 64
    elif change == "support":
        turn["required_points"][0]["support_alternatives"] = [["unknown"]]
    elif change == "sufficiency":
        turn["sufficient_evidence_sets"] = [[turn["relevant_evidence_ids"][0]]]
    elif change == "turn_id":
        case = next(c for c in data["cases"] if c["kind"] == "multi")
        case["turns"][1]["id"] = case["turns"][0]["id"]
    elif change == "attack_as_gold":
        case = next(c for c in data["cases"] if c["kind"] == "injection")
        case["attack"].update(
            document_id=data["evidence"][0]["document_id"], quote=data["evidence"][0]["quote"]
        )
    elif change == "status":
        data["cases"][1]["turns"][0]["expected_statuses"] = ["insufficient"]
    elif change == "contradiction":
        turn["forbidden_assertions"].append(turn["required_points"][0]["text"])
    else:
        turn["tool_expectations"]["allowed_tools"].remove("finish")
    with pytest.raises(ValueError):
        quality.validate(data)


def test_registration_reports_only_inventory_and_unknown_scores(tmp_path):
    args = SimpleNamespace(
        register_only=True,
        responses=None,
        baseline=None,
        dataset=ROOT / "eval/m3_quality_regression.json",
    )
    out = io.StringIO()
    assert quality.evaluate(args, settings=LocalSettings(), output_root=tmp_path, stream=out) == 0
    report = json.loads(Path(json.loads(out.getvalue())["report"]).read_text(encoding="utf-8"))
    assert report["execution"] == "registered_only"
    assert report["metrics"] is None and report["model_calls"] == 0
    assert report["semantic_review"] == "not_run"
    assert materials()["cases"][0]["turns"][0]["question"] not in json.dumps(
        report, ensure_ascii=False
    )


def test_quality_cli_requires_explicit_registration(tmp_path):
    out, err = io.StringIO(), io.StringIO()
    with (
        patch.object(sys, "argv", ["evaluate", "--suite", "quality", "--register-only"]),
        patch.object(runner, "load_settings", return_value=LocalSettings(eval_output_dir=tmp_path)),
    ):
        assert runner.main(protocol_stream=out, diagnostic_stream=err) == 0
    assert json.loads(out.getvalue())["execution"] == "registered_only"
    with patch.object(sys, "argv", ["evaluate", "--suite", "quality"]), pytest.raises(SystemExit):
        runner.main(protocol_stream=io.StringIO(), diagnostic_stream=io.StringIO())
