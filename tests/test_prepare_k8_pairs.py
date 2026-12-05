"""Pairing plans keep frozen selection and conversation semantics, with no model calls."""

import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare_k8_pairs as preflight
from test_public_filings import authoring, document, quote, snapshot

from kb_agent.evaluation import public_filings


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


@pytest.fixture
def package(tmp_path):
    source, snap = authoring(), snapshot()
    snap["documents"].append(document("held_2025", "held", ["留出自编报告\n营业收入 7万元"]))
    source["cases"].append(
        dict(
            id="h01",
            family_id="held",
            split="holdout",
            type="fact",
            documents=["held_2025"],
            question="留出自编公司营业收入是多少？",
            answer_points=[dict(text="7万元", support=[[quote("held_2025", 1, "营业收入 7万元")]])],
        )
    )
    first = source["cases"][0]
    turn = {key: copy.deepcopy(first[key]) for key in ("type", "question", "answer_points")}
    second = copy.deepcopy(turn)
    second["question"] = "请再核对这一年营业收入。😀"
    source["cases"].append(
        dict(id="c01", family_id="co", documents=["co_2024"], turns=[turn, second])
    )
    candidates, _ = public_filings.compile_candidates(source, snap)
    write(tmp_path / "snapshot.json", snap)
    write(tmp_path / "candidates.json", candidates)
    # Deliberately reverse the main sidecar: execution must retain candidate order.
    write(tmp_path / "cases-main-regression.json", ["c01", "q01"])
    write(tmp_path / "cases-variants.json", ["q02", "q03"])
    write(tmp_path / "variants.json", {"q02": "q01", "q03": "q01"})
    freeze = public_filings.freeze_record(
        candidates,
        tmp_path / "candidates.json",
        snap,
        tmp_path / "snapshot.json",
        {"protocol": public_filings.MANIFEST, "filings": []},
        "1" * 64,
        sidecars=[tmp_path / name for name in preflight.SIDECARS],
    )
    freeze["sealed"] = {"path": str(tmp_path / "never-open-this.json")}
    write(tmp_path / "freeze.json", freeze)
    return tmp_path, candidates


def test_main_variants_and_all_preserve_frozen_turn_order_without_text(package, monkeypatch):
    directory, candidates = package
    original_read = Path.read_bytes
    reads = []

    def read(path):
        reads.append(path.name)
        assert path.name != "never-open-this.json"
        return original_read(path)

    monkeypatch.setattr(Path, "read_bytes", read)
    main = preflight.prepare(directory, directory / "snapshot.json")
    assert main["counts"] == {"cases": 3, "turns": 4, "multi_cases": 1}
    assert [case["case_id"] for case in main["cases"]] == ["q01", "c01", "h01"]
    conversation = main["cases"][1]
    assert [turn["turn_id"] for turn in conversation["turns"]] == ["t1", "t2"]
    question = candidates["cases"][-1]["turns"][-1]["question"]
    assert (
        conversation["turns"][-1]["question_sha256"]
        == hashlib.sha256(question.encode("utf-8")).hexdigest()
    )
    serialized = json.dumps(main, ensure_ascii=False)
    assert question not in serialized and "营业收入" not in serialized
    variants = preflight.prepare(directory, directory / "snapshot.json", suite="variants")
    assert [case["case_id"] for case in variants["cases"]] == ["q02", "q03"]
    all_cases = preflight.prepare(directory, directory / "snapshot.json", suite="all")
    assert all_cases["counts"] == {"cases": 5, "turns": 6, "multi_cases": 1}
    assert main["aggregation_unit"] == "turn" and main["per_turn_weight"] == 1
    assert set(reads) == {"snapshot.json", "candidates.json", "freeze.json", *preflight.SIDECARS}


@pytest.mark.parametrize("name", ["candidates.json", "snapshot.json", *preflight.SIDECARS])
def test_changed_frozen_bytes_are_rejected(package, name):
    directory, _ = package
    path = directory / name
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(preflight.PreflightFailed):
        preflight.prepare(directory, directory / "snapshot.json")


@pytest.mark.parametrize(
    "main,variants,code",
    [
        (["q01", "c01", "q02"], ["q02", "q03"], "OVERLAPPING_CASE_SELECTION"),
        (["q01"], ["q02", "q03"], "INCOMPLETE_CASE_SELECTION"),
        (["q01", "c01", "h01"], ["q02", "q03"], "CASE_OUTSIDE_REGRESSION"),
        (["q01", "c01", "unknown"], ["q02", "q03"], "CASE_OUTSIDE_REGRESSION"),
        (["q01", "c01", "q01"], ["q02", "q03"], "DUPLICATE_CASE_SELECTION"),
    ],
)
def test_lists_must_form_an_exclusive_complete_regression_partition(package, main, variants, code):
    directory, _ = package
    freeze_path = directory / "freeze.json"
    freeze = json.loads(freeze_path.read_bytes())
    for name, ids in zip(preflight.SIDECARS[:2], (main, variants), strict=True):
        path = directory / name
        write(path, ids)
        freeze["sidecars"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
    write(freeze_path, freeze)
    with pytest.raises(preflight.PreflightFailed, match=code):
        preflight.prepare(directory, directory / "snapshot.json")


def test_cli_writes_only_a_new_plan_and_sanitizes_failures(package, capsys):
    directory, _ = package
    output = directory / "plan.json"
    args = [
        "--package",
        str(directory),
        "--snapshot",
        str(directory / "snapshot.json"),
        "--output",
        str(output),
    ]
    assert preflight.main(args) == 0
    assert json.loads(capsys.readouterr().out)["counts"]["turns"] == 4
    original = output.read_bytes()
    assert preflight.main(args) == 1
    assert json.loads(capsys.readouterr().out) == {"ok": False, "error": "OUTPUT_EXISTS"}
    assert output.read_bytes() == original
    (directory / "snapshot.json").write_text("invalid self-authored input", encoding="utf-8")
    args[-1] = str(directory / "bad-plan.json")
    assert preflight.main(args) == 1
    assert json.loads(capsys.readouterr().out) == {"ok": False, "error": "PREFLIGHT_FAILED"}
    assert not (directory / "bad-plan.json").exists()
