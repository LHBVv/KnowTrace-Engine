"""Small fixed controls must expose false acceptance and preserve incomplete attempts."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kb_agent.config import LocalSettings
from kb_agent.evaluation import judge_controls as controls
from kb_agent.evaluation.common import digest
from kb_agent.evaluation.recording import RecordedGateway
from kb_agent.llm.openai_compatible import OpenAICompatibleGateway


def judgments(data, verdict=None):
    return [
        dict(
            id=r["id"],
            material_sha256=digest(r["material"]),
            verdict=verdict or r["reference"],
            reason="synthetic test",
        )
        for r in data["cases"]
    ]


def test_frozen_controls_and_reference_scoring():
    data, _ = controls.load(LocalSettings())
    assert digest(data) == "229caf4e1a4489885d7dda8e5264a19357bfc1c415d74d45c43f4fa5d766268d"
    good = controls.summary(data, judgments(data))
    assert good["all_controls_match"] and good["human_calibration"] == "pending"
    bad = controls.summary(data, judgments(data, "supported"))
    assert bad["reference_agreement"]["value"] == 0.5
    assert bad["false_accepts"] == bad["negative_controls"] == 6
    assert bad["complete_pairs"]["value"] == 0
    assert not bad["all_controls_match"]
    missing = controls.summary(data, [])
    assert missing["not_run"] == 12 and missing["reference_agreement"]["value"] == 0
    mismatched = judgments(data)
    mismatched[0]["material_sha256"] = "bad"
    with pytest.raises(ValueError):
        controls.summary(data, mismatched)


def run(tmp_path, mode):
    settings = LocalSettings()
    data, sha = controls.load(settings)
    payloads = []
    actual = OpenAICompatibleGateway(settings)

    def complete(payload, **control):
        actual._snapshot(payload)
        payloads.append(payload)
        row = data["cases"][len(payloads) - 1]
        assert json.loads(payload["messages"][1]["content"]) == row["material"]
        if mode == "capacity":
            raise ValueError("over budget")
        control["observer"](True)
        if mode == "transport":
            raise TimeoutError()
        control["observer"](False)
        return dict(
            choices=[
                dict(
                    finish_reason="length" if mode == "truncated" else "stop",
                    message=dict(
                        content="broken"
                        if mode == "invalid"
                        else json.dumps(
                            dict(
                                verdict=row["reference"],
                                reason="synthetic test",
                            )
                        )
                    ),
                )
            ],
            usage=dict(prompt_tokens=20, completion_tokens=8),
        ), dict(input_tokens=21, output_budget=256)

    gateway = RecordedGateway(SimpleNamespace(complete_bounded=complete), tmp_path / "calls.json")
    report = {}
    args = dict(check=lambda: None, progress=lambda *a, **k: None)
    if mode == "transport":
        with pytest.raises(ValueError, match="EVALUATION_REVIEW_UNCERTAIN"):
            controls.execute(tmp_path, data, sha, gateway, settings, report, **args)
    else:
        controls.execute(tmp_path, data, sha, gateway, settings, report, **args)
    count = len(payloads)
    with pytest.raises(FileExistsError):
        controls.execute(tmp_path, data, sha, gateway, settings, report, **args)
    assert len(payloads) == count
    return report


def test_reference_labels_not_sent_and_directory_cannot_repeat(tmp_path):
    report = run(tmp_path, "normal")
    assert report["execution"] == "completed" and report["qa_calls"] == 0
    assert report["summary"]["all_controls_match"]
    assert report["cost"]["request_attempts"] == 12
    assert report["cost"]["input_tokens"] == 240
    assert all("raw_response" in r for r in report["judgments"])


def test_uncertain_transport_stops_remaining_controls(tmp_path):
    report = run(tmp_path, "transport")
    assert report["execution"] == "stopped"
    assert report["summary"]["not_run"] == 11
    assert report["summary"]["uncertain"] == 1
    assert report["cost"]["request_attempts"] == 1
    assert report["cost"]["input_tokens"] is None


@pytest.mark.parametrize("mode", ["capacity", "truncated", "invalid"])
def test_unknown_reviews_are_not_passes_or_retried(tmp_path, mode):
    report = run(tmp_path, mode)
    assert report["summary"]["uncertain"] == 12
    assert not report["summary"]["all_controls_match"]
    assert len(report["calls"]) == 12
    assert report["cost"]["request_attempts"] == (0 if mode == "capacity" else 12)


def driver_module():
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts/check_quality_judge.py"
    spec = importlib.util.spec_from_file_location("judge_driver_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_retired_live_entry_stops_before_configuration_or_fixture(monkeypatch):
    module = driver_module()
    monkeypatch.setattr(sys, "argv", ["judge", "--run"])
    monkeypatch.setattr(module, "load_settings", lambda *a: pytest.fail("configuration read"))
    monkeypatch.setattr(module, "load", lambda *a: pytest.fail("fixture read"))
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 2
