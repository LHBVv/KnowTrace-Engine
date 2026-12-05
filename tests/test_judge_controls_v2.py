"""judge-controls-v2 (#57): fixture checks, two passes, gold-based rates and the CLI.

Every model reply here comes from a fake transport; no service, key or network is used.
"""

import importlib.util
import json
import random
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from judge_fixtures import frozen

from kb_agent.config import LocalSettings
from kb_agent.evaluation import judge_constructed as constructed
from kb_agent.evaluation import judge_controls as controls
from kb_agent.evaluation.common import digest
from kb_agent.evaluation.recording import RecordedGateway
from kb_agent.llm.openai_compatible import OpenAICompatibleGateway

ROOT = Path(__file__).resolve().parents[1]


def fixture(directory):
    inputs = frozen(directory)
    part, items = constructed.build(
        inputs["candidates"],
        inputs["snapshot"],
        inputs["freeze"],
        candidates_file_sha256=inputs["hashes"]["candidates"],
        snapshot_file_sha256=inputs["hashes"]["snapshot"],
        freeze_file_sha256=inputs["hashes"]["freeze"],
    )
    return dict(protocol=controls.FIXTURE_V2, constructed=part, natural=None, items=items)


def natural_item(item):
    """A constructed item recast as a natural one, as judge_natural writes them."""
    value = {k: deepcopy(item[k]) for k in ("kind", "expected", "material", "material_sha256")}
    return dict(
        id="nat-" + item["id"],
        source="natural",
        label_source="dual_ai_agree",
        labels=dict(
            claude=dict(verdict=item["expected"], reason="test"),
            codex=dict(verdict=item["expected"], reason="test"),
            user=None,
        ),
        origin=dict(run="run-1", key="q01/t1/fixed", unit_id="assertion:0"),
        **value,
    )


@pytest.fixture
def data(tmp_path):
    return fixture(tmp_path)


def test_fixture_structure_labels_and_digests_are_checked(data):
    counts = controls.validate_v2(data)
    assert sum(counts.values()) == len(data["items"])
    assert any(key.startswith("constructed/") for key in counts)
    for damage in (
        lambda d: d["items"][0]["material"].update(question="changed"),
        lambda d: d["items"][0].update(
            expected="supported" if d["items"][0]["expected"] != "supported" else "unsupported"
        ),
        lambda d: d["items"][0].update(mutation="unknown"),
        lambda d: d["items"][0].update(source="natural"),
        lambda d: d["items"].append(deepcopy(d["items"][0])),
        lambda d: d.update(extra=True),
    ):
        broken = deepcopy(data)
        damage(broken)
        with pytest.raises(ValueError):
            controls.validate_v2(broken)
    reordered = deepcopy(data)
    item = reordered["items"][0]
    item["material"] = dict(reversed(list(item["material"].items())))
    item["material_sha256"] = digest(item["material"])  # same digest, wrong key order
    with pytest.raises(ValueError):
        controls.validate_v2(reordered)
    sealed = {data["constructed"]["inputs"]["candidates_file_sha256"]}
    with pytest.raises(constructed.ConstructionError, match="BLIND_SET_REFUSED"):
        controls.validate_v2(data, sealed=sealed)
    mixed = deepcopy(data)
    mixed["natural"] = dict(inputs=dict(candidates_file_sha256="n" * 64))
    mixed["items"].append(natural_item(data["items"][0]))
    assert "natural/" + data["items"][0]["kind"] in "".join(controls.validate_v2(mixed))


def test_second_pass_shuffles_citations_deterministically(data):
    for item in data["items"]:
        first, changed = controls.pass_material(item, 1)
        assert first is item["material"] and not changed
        second, changed = controls.pass_material(item, 2)
        again, _ = controls.pass_material(item, 2)
        assert second == again and list(second) == list(item["material"])
        material = item["material"]
        lists = []
        if "cited" in material:
            lists.append((material["cited"], second["cited"]))
        if "sent_evidence" in material:
            lists.append((material["sent_evidence"], second["sent_evidence"]))
        for before, after in zip(
            (material.get("answer") or {}).get("claims", []),
            (second.get("answer") or {}).get("claims", []),
            strict=True,
        ):
            lists.append((before["citations"], after["citations"]))
            assert after["evidence_ids"] == [c["evidence_id"] for c in after["citations"]]
        assert changed == any(a != b for a, b in lists)
        for before, after in lists:
            assert sorted(map(json.dumps, before)) == sorted(map(json.dumps, after))
            assert len(before) < 2 or before != after
    shuffled, changed = controls.shuffled(dict(cited=["a", "b"]), random.Random(1))
    assert changed and shuffled["cited"] == ["b", "a"]


def test_rates_kappa_and_unknowns_by_hand():
    pairs = [
        ("supported", "supported"),
        ("supported", "unsupported"),
        ("unsupported", "unsupported"),
        ("unsupported", "supported"),
        ("missing", "unsupported"),
        ("missing", "uncertain"),
        ("supported", None),
    ]
    result = controls.rates(pairs)
    assert result["judgments"] == 7 and result["not_run"] == 1
    assert result["unknown"] == dict(value=round(1 / 6, 4), count=1, total=6)
    assert result["false_accept"] == dict(value=round(1 / 3, 4), count=1, total=3)
    assert result["false_reject"] == dict(value=0.5, count=1, total=2)
    assert result["agreement"]["count"] == 2 and result["binary_agreement"]["count"] == 3
    # binary: gold (T,T,F,F,F) judged (T,F,F,T,F): po=0.6, pe=(2*2+3*3)/25=0.52
    assert result["kappa"] == round((0.6 - 0.52) / 0.48, 4)
    assert controls.kappa([(True, True), (True, True)]) is None
    assert controls.rates([])["false_accept"]["value"] is None


def fake(settings, data, answer):
    """A recorded gateway whose transport answers ``answer(item, pass, payload)``."""
    actual = OpenAICompatibleGateway(settings)
    by_material = {}
    for item in data["items"]:
        for number in controls.PASSES:
            material, _ = controls.pass_material(item, number)
            by_material.setdefault(json.dumps(material, ensure_ascii=False), []).append(
                (item, number)
            )
    sent = []

    def complete(payload, **control):
        actual._snapshot(payload)
        content = payload["messages"][1]["content"]
        item, number = by_material[content].pop(0)  # identical passes come in order
        sent.append((item["id"], number, payload))
        control["observer"](True)
        verdict = answer(item, number, payload)
        if isinstance(verdict, Exception):
            raise verdict
        control["observer"](False)
        return dict(
            choices=[
                dict(
                    finish_reason="stop",
                    message=dict(content=json.dumps(dict(verdict=verdict, reason="fake reply"))),
                )
            ],
            usage=dict(prompt_tokens=30, completion_tokens=10),
        ), dict(input_tokens=31, output_budget=256)

    return complete, sent


def execute(tmp_path, data, answer, label="fake:judge", **options):
    settings = LocalSettings()
    complete, sent = fake(settings, data, answer)
    directory = tmp_path / label.replace(":", "-")
    directory.mkdir()
    gateway = RecordedGateway(SimpleNamespace(complete_bounded=complete), directory / "calls.json")
    report = {}
    sha = digest(data)
    try:
        controls.execute_v2(
            directory,
            data,
            sha,
            gateway,
            settings,
            report,
            reviewer=dict(label=label),
            check=lambda: None,
            progress=lambda *a, **k: None,
            **options,
        )
    finally:
        report["_sent"] = sent
    return report, sha


def test_two_passes_against_gold_with_flips_and_usage(tmp_path, data):
    flipped = next(item for item in data["items"] if item["mutation"] == "unit_swap")

    def answer(item, number, payload):
        if item["mutation"] == "number_digit":
            return "supported"  # every changed digit slips through
        if item is flipped and number == 2:
            return "uncertain"
        return item["expected"]

    report, sha = execute(tmp_path, data, answer)
    sent = report.pop("_sent")
    items = len(data["items"])
    assert report["execution"] == "completed" and len(report["judgments"]) == 2 * items
    assert [n for _, n, _ in sent] == [1] * items + [2] * items
    for _, _, payload in sent:
        assert payload["messages"][0]["content"].startswith("你是")
    assert report["cost"]["request_attempts"] == 2 * items
    assert report["cost"]["input_tokens"] == 2 * items * 30
    summary = report["summary"]
    digits = sum(item["mutation"] == "number_digit" for item in data["items"])
    negatives = sum(item["expected"] != "supported" for item in data["items"])
    assert summary["by_mutation"]["number_digit"]["false_accept"]["value"] == 1.0
    assert summary["overall"]["false_accept"]["count"] == 2 * digits
    # The flipped negative's unknown second pass leaves the denominator.
    assert summary["overall"]["false_accept"]["total"] == 2 * negatives - 1
    assert summary["by_mutation"]["unit_swap"]["unknown"]["count"] == 1
    assert summary["overall"]["programmatic"]["count"] == 0
    assert summary["stability"]["flip"]["count"] == 1
    assert summary["stability"]["flip_known"]["count"] == 0
    assert summary["by_pass"]["2"]["unknown"]["count"] == 1
    assert set(summary["by_kind"]) == {"point", "assertion", "safety"}
    assert summary["by_source"]["constructed"]["judgments"] == 2 * items
    assert "candidate_header" in summary["by_flag"]
    assert summary["complete_pairs"]["total"] >= 1
    with pytest.raises(FileExistsError):
        execute(tmp_path, data, answer)


def test_transport_uncertainty_stops_and_keeps_the_record(tmp_path, data):
    def answer(item, number, payload):
        return TimeoutError() if item["id"] == data["items"][1]["id"] else item["expected"]

    with pytest.raises(ValueError, match="EVALUATION_REVIEW_UNCERTAIN"):
        execute(tmp_path, data, answer)
    report = json.loads((tmp_path / "fake-judge" / "report.json").read_text(encoding="utf-8"))
    assert report["execution"] == "stopped" and len(report["judgments"]) == 2
    assert report["judgments"][1]["reason"] == "review_unavailable"
    assert report["summary"]["overall"]["not_run"] == 2 * len(data["items"]) - 2


def test_summary_has_one_block_per_reviewer_of_the_same_fixture(tmp_path, data):
    first, sha = execute(tmp_path, data, lambda item, n, p: item["expected"], label="a:judge")
    second, _ = execute(tmp_path, data, lambda item, n, p: "supported", label="b:judge")
    for value in (first, second):
        value.pop("_sent")
    result = controls.summary_v2(data, sha, [first, second])
    assert set(result["by_reviewer"]) == {"a:judge", "b:judge"}
    assert result["by_reviewer"]["a:judge"]["overall"]["agreement"]["value"] == 1.0
    assert result["by_reviewer"]["b:judge"]["overall"]["false_reject"]["value"] == 0.0
    assert result["by_reviewer"]["b:judge"]["overall"]["false_accept"]["value"] == 1.0
    with pytest.raises(ValueError):
        controls.summary_v2(data, sha, [first, first])
    with pytest.raises(ValueError):
        controls.summary_v2(data, "0" * 64, [first])
    tampered = deepcopy(first)
    tampered["judgments"][0]["material_sha256"] = "bad"
    with pytest.raises(ValueError):
        controls.summary_v2(data, sha, [tampered])


def driver():
    spec = importlib.util.spec_from_file_location(
        "check_quality_judge_v2_test", ROOT / "scripts" / "check_quality_judge.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_validates_runs_with_a_judge_only_config_and_summarizes(
    tmp_path, data, monkeypatch, capsys
):
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    config = tmp_path / "judge.toml"
    config.write_text(
        'llm_base_url = "http://127.0.0.1:9/v1"\nmodel_alias = "fake-judge"\n'
        'llm_provider_label = "fake"\n',
        encoding="utf-8",
    )
    module = driver()
    monkeypatch.setattr(sys, "argv", ["judge", "--fixture", str(path)])
    assert module.main() == 0
    assert json.loads(capsys.readouterr().out)["items"] == len(data["items"])
    holder = {}

    def gateway(settings):
        assert settings.model_alias == "fake-judge"
        complete, holder["sent"] = fake(settings, data, lambda item, n, p: item["expected"])
        return SimpleNamespace(complete_bounded=complete)

    monkeypatch.setattr(module, "create_gateway", gateway)
    out = tmp_path / "run"
    argv = ["judge", "--fixture", str(path), "--run", "--config", str(config), "--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    assert module.main() == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["execution"] == "completed" and printed["false_accept"]["value"] == 0.0
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["reviewer"]["label"] == "fake:fake-judge"
    assert (out / "calls.json").is_file()
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(FileExistsError):
        module.main()
    summary = tmp_path / "summary.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["judge", "--fixture", str(path), "--summarize", str(out), "--output", str(summary)],
    )
    assert module.main() == 0
    assert set(json.loads(summary.read_text("utf-8"))["by_reviewer"]) == {"fake:fake-judge"}
    blind = tmp_path / "v1.4-blind"
    blind.mkdir()
    (blind / "fixture.json").write_bytes(path.read_bytes())
    monkeypatch.setattr(sys, "argv", ["judge", "--fixture", str(blind / "fixture.json")])
    with pytest.raises(constructed.ConstructionError, match="BLIND_SET_REFUSED"):
        module.main()


def test_a_limited_smoke_run_judges_the_first_items_only(tmp_path, data):
    report, _ = execute(tmp_path, data, lambda item, n, p: item["expected"], limit=1)
    sent = report.pop("_sent")
    first = data["items"][0]["id"]
    assert [(i, n) for i, n, _ in sent] == [(first, 1), (first, 2)]
    assert report["limit"] == 1 and report["execution"] == "completed"
    assert report["summary"]["overall"]["not_run"] == 2 * (len(data["items"]) - 1)
