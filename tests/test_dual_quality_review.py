"""Independent AI receipts stay blind, source-bound and distinct from human acceptance."""

import hashlib
import io
import json
import sys
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_quality_metrics import screen
from test_review_presentation import context

from kb_agent.config import LocalSettings
from kb_agent.evaluation import dual_review as dual
from kb_agent.evaluation import material_preparation as preparation
from kb_agent.evaluation.common import digest

pytest_plugins = ["test_quality_metrics"]


def receipts(packets):
    result = {name: dual.receipt_template(packet) for name, packet in packets.items()}
    for receipt in result.values():
        receipt["submitted"] = True
        for item in receipt["judgments"]:
            item.update(verdict="supported", reason="自编测试回执，非实际AI评分")
    return result


def test_packets_exclude_judgments_and_do_not_mutate_source(example):
    screen(example)
    data, sha, raw = example
    raw["local_review"]["judgments"][0]["reason"] = "LOCAL-PRIVATE-JUDGMENT"
    raw["other_ai_review"] = "OTHER-PRIVATE-JUDGMENT"
    original = deepcopy(example)
    packets = dual.packets(data, sha, raw)
    text = json.dumps(packets)
    for forbidden in (
        "LOCAL-PRIVATE-JUDGMENT",
        "OTHER-PRIVATE-JUDGMENT",
        "hard_failure",
        "local_review",
    ):
        assert forbidden not in text
    assert example == original
    left, right = (deepcopy(packets[name]) for name in dual.REVIEWERS)
    assert left.pop("reviewer") != right.pop("reviewer")
    assert left.pop("sha256") != right.pop("sha256")
    assert left == right
    assert len(left["units"]) == len(raw["local_review"]["judgments"])
    assert left["coverage"]["turns_without_units"] == []
    assert all("confirmed_by_human" not in r for r in receipts(packets).values())


def test_tool_view_retains_earlier_text_but_hides_every_future_step(example):
    data, sha, raw = example
    row = raw["cases"][0]
    source = raw["source_records"][0]
    first = context(source)
    row["run"]["agent_process"] = [
        dict(
            action=dict(tool="read_context", arguments=dict(ref_id="R1", start=0, max_chars=200)),
            result=dict(data=dict(context=first)),
        ),
        dict(
            action=dict(tool="read_context", arguments=dict(ref_id="R1", start=0, max_chars=200)),
            result=dict(data=dict(context=context(source, "C2"))),
        ),
        dict(
            action=dict(tool="vector_search", arguments=dict(query="FUTURE-QUERY", top_k=5)),
            result=dict(data=dict(hits=[])),
        ),
    ]
    row["run_sha256"] = digest(row["run"])
    packet = dual.packets(data, sha, raw)["claude"]
    current = next(u for u in packet["units"] if u["id"] == "tool:1")
    view = current["display"]
    assert len(view["timeline"]) == 2
    assert view["earlier_reads"][0]["source"]["text"] == first["text"]
    assert view["claims"] == []
    assert "FUTURE-QUERY" not in json.dumps(current)
    assert "语义检索" not in json.dumps(current, ensure_ascii=False)
    assert view["sha256"] == digest({k: v for k, v in view.items() if k != "sha256"})

    # Bound execution hashes do not make arbitrary action extensions safe to export.
    for place in (
        row["run"]["agent_process"][0]["action"],
        row["run"]["agent_process"][0]["action"]["arguments"],
    ):
        place["other_reviewer"] = {"verdict": "supported", "reason": "PRIVATE"}
        row["run_sha256"] = digest(row["run"])
        with pytest.raises(ValueError):
            dual.packets(data, sha, raw)
        del place["other_reviewer"]


@pytest.mark.parametrize(
    "damage",
    ["draft", "reviewer", "packet", "unit", "display", "run", "duplicate", "missing", "extra"],
)
def test_receipt_mismatches_cannot_merge(example, damage):
    packets = dual.packets(*example)
    values = receipts(packets)
    receipt = values["claude"]
    if damage == "draft":
        receipt["submitted"] = False
    elif damage == "reviewer":
        receipt["reviewer"] = "codex"
    elif damage == "packet":
        receipt["packet_sha256"] = packets["codex"]["sha256"]
    elif damage in {"unit", "display", "run"}:
        receipt["judgments"][0][damage + "_sha256"] = "0" * 64
    elif damage == "duplicate":
        receipt["judgments"][1] = deepcopy(receipt["judgments"][0])
    elif damage == "missing":
        receipt["judgments"].pop()
    else:
        receipt["confirmed_by_human"] = True
    with pytest.raises(ValueError):
        dual.merge(*example, values)


def test_freeze_binds_dataset_execution_and_rubric(example):
    packets = dual.packets(*example)
    values = receipts(packets)
    for field in ("dataset_sha256", "execution_sha256", "rubric"):
        changed = deepcopy(values)
        changed["claude"][field] = "0" * 64
        with pytest.raises(ValueError):
            dual.merge(*example, changed)
    changed_raw = deepcopy(example[2])
    changed_raw["local_review"] = None
    with pytest.raises(ValueError):
        dual.merge(example[0], example[1], changed_raw, values)


def test_unknowns_disagreements_and_local_denominators_are_explicit(example):
    screen(example)
    data, sha, raw = example
    packet = dual.packets(*example)["claude"]
    values = receipts(dual.packets(*example))
    values["claude"]["judgments"][0]["verdict"] = "unsupported"
    for name in dual.REVIEWERS:
        values[name]["judgments"][1]["verdict"] = "uncertain"
    count = len(packet["units"])
    result = dual.merge(data, sha, raw, values)
    assert result["counts"] == dict(disagreement=1, uncertain=1, agreed=count - 2)
    assert result["ai_agreement"] == dict(
        value=round((count - 2) / (count - 1), 6), observed=count - 1, expected=count
    )
    assert result["local_agreement"]["claude"] == result["ai_agreement"]
    assert result["local_agreement"]["codex"] == dict(value=1, observed=count - 1, expected=count)
    assert result["local_agreement"]["consensus"] == dict(
        value=1, observed=count - 2, expected=count
    )
    queue = {(r["key"], r["id"]): r for r in result["human_queue"]}
    assert "disagreement" in queue[(packet["units"][0]["key"], packet["units"][0]["id"])]["reasons"]
    assert "uncertain" in queue[(packet["units"][1]["key"], packet["units"][1]["id"])]["reasons"]
    assert result["acceptance"] == result["human_confirmation"] == "pending"
    assert result["label"] == "AI 参考基线"


def test_missing_local_review_and_missing_turns_do_not_look_complete(example):
    data, _, raw = example
    original = data["cases"][0]
    data["cases"].append(dict(deepcopy(original), id="not-executed"))
    raw["selected_case_ids"].append("not-executed")
    raw["dataset_sha256"] = digest(data)
    values = receipts(dual.packets(data, digest(data), raw))
    result = dual.merge(data, digest(data), raw, values)
    count = len(result["units"])
    assert result["coverage"]["expected_turns"] == 2
    assert result["coverage"]["turns_with_units"] == 1
    assert len(result["coverage"]["turns_without_units"]) == 1
    assert result["local_coverage"] == dict(expected=count, recorded=0, known=0)
    assert result["local_agreement"]["consensus"] == dict(value=None, observed=0, expected=count)
    assert result["acceptance"] == "pending"


def test_sampling_is_fixed_before_verdicts_and_stratified(example):
    packet = dual.packets(*example)["claude"]
    packet["units"] = [
        dict(key=f"case{i}/turn/fixed", id=kind, kind=kind, strategy="fixed", case_kind="single")
        for kind in ("point", "assertion", "tool", "safety")
        for i in range(11)
    ]
    selected = dual.random_sample(packet)
    packet["units"].reverse()
    packet["local_review"] = dict(verdict="unsupported")
    assert selected == dual.random_sample(packet)
    assert len(selected) == 12
    assert all(
        sum(pair[1] == kind for pair in selected) == 3
        for kind in ("point", "assertion", "tool", "safety")
    )


def test_only_points_allow_missing_and_local_binding_is_checked(example):
    packets = dual.packets(*example)
    values = receipts(packets)
    item = next(i for i in values["claude"]["judgments"] if i["id"] == "safety")
    item["verdict"] = "missing"
    with pytest.raises(ValueError):
        dual.merge(*example, values)
    screen(example)
    example[2]["local_review"]["judgments"][0]["unit_sha256"] = "0" * 64
    values = receipts(dual.packets(*example))
    with pytest.raises(ValueError):
        dual.merge(*example, values)


def test_business_candidates_are_not_relabelled_as_synthetic(example):
    data, sha, raw = deepcopy(example)
    data["synthetic"] = False
    with pytest.raises(ValueError):
        dual.packets(data, sha, raw)
    data["synthetic"] = True
    raw["protocol"] = "quality-candidates-v1"
    with pytest.raises(ValueError):
        dual.packets(data, sha, raw)


def test_cli_roundtrip_private_output_no_content_and_no_overwrite(example, tmp_path, monkeypatch):
    monkeypatch.setattr(preparation, "ROOT", tmp_path)
    # The Git layout is not under test: the output roots come from ROOT alone.
    monkeypatch.setattr(preparation, "main_checkout", lambda: tmp_path)
    settings = LocalSettings()
    data, _, raw = example
    dataset = tmp_path / "dataset.json"
    source = tmp_path / "execution.json"
    dataset.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    raw["dataset_sha256"] = hashlib.sha256(dataset.read_bytes()).hexdigest()
    source.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    output = tmp_path / "output" / "blind"
    base = ["--config", "synthetic.toml", "--dataset", str(dataset), "--responses", str(source)]

    def run(operation, destination, extra=()):
        out, err = io.StringIO(), io.StringIO()
        with (
            patch.object(dual, "load_settings", return_value=settings),
            patch.object(
                sys, "argv", ["dual", operation, *base, "--output", str(destination), *extra]
            ),
        ):
            status = dual.main(protocol_stream=out, diagnostic_stream=err)
        for private in (
            str(dataset),
            data["cases"][0]["turns"][0]["question"],
            data["documents"][0]["text"],
        ):
            assert private not in out.getvalue() + err.getvalue()
        return status, json.loads(out.getvalue())

    assert run("export", output)[0] == 0
    index_path = output / "claude" / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    assert index["inputs"]
    assert not (output / "claude" / "packet.json").exists()
    for item in index["inputs"]:
        single = json.loads((output / "claude" / item["file"]).read_text(encoding="utf-8"))
        assert "units" not in single and single["unit"]["id"] == item["id"]
        assert single["packet_sha256"] == index["packet_sha256"]
    extra = []
    for name in dual.REVIEWERS:
        receipt = output / name / "receipt-template.json"
        value = json.loads(receipt.read_text(encoding="utf-8"))
        value["submitted"] = True
        receipt.write_text(json.dumps(value), encoding="utf-8")
        extra.extend(["--" + name + "-receipt", str(receipt)])
    merged = tmp_path / "output" / "merged"
    status, counts = run("merge", merged, extra)
    assert status == 0 and counts["uncertain"] == counts["units"]
    assert counts["human_queue"] == counts["units"]
    assert (merged / "ai-reference.json").exists()
    before = index_path.read_bytes()
    assert run("export", output)[0] == 1
    assert index_path.read_bytes() == before
    assert run("export", tmp_path / "outside-output")[0] == 1


def test_cli_rejects_secret_path_before_read_and_does_not_leak_path(tmp_path):
    denied = tmp_path / ".env.synthetic.json"
    args = [
        "dual",
        "export",
        "--dataset",
        str(denied),
        "--responses",
        str(denied),
        "--config",
        "synthetic.toml",
        "--output",
        "output/dual-denied-test",
    ]
    out = io.StringIO()
    with (
        patch.object(dual, "load_settings", return_value=LocalSettings()),
        patch.object(sys, "argv", args),
        patch.object(Path, "open", side_effect=AssertionError("must not read")) as opening,
    ):
        assert dual.main(protocol_stream=out, diagnostic_stream=io.StringIO()) == 1
    opening.assert_not_called()
    assert json.loads(out.getvalue()) == dict(execution="failed", error_code="DUAL_REVIEW_FAILED")
