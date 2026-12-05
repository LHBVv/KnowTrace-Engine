"""#57 part B: natural units sampled blind, two receipts merged, disagreements listed.

The run is the self-authored business fixture of the dual-review tests; no real run,
review file or model is read.
"""

import importlib.util
import json
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_business_dual_review import bind, row
from test_business_evaluation import candidates, library, snapshot
from test_judge_controls_v2 import fixture as constructed_fixture

from kb_agent.evaluation import business, business_review
from kb_agent.evaluation import judge_constructed as constructed
from kb_agent.evaluation import judge_controls as controls
from kb_agent.evaluation import judge_natural as natural
from kb_agent.evaluation import material_preparation as prep
from kb_agent.evaluation.common import digest

ROOT = Path(__file__).resolve().parents[1]


def example():
    snap = snapshot()
    value = SimpleNamespace(snapshot=snap, data=candidates(snap), prior={})
    value.records = [
        dict(
            r,
            source_id="1" * 32,
            doc_id="1" * 32,
            source="Self-authored fixture",
            record_text_sha256=prep.text_sha(r["text"]),
        )
        for r in library()
    ]
    value.raw = dict(
        protocol=business.EXECUTION,
        source_category="desensitized-business",
        synthetic_only=False,
        split="regression",
        strategies=["fixed"],
        selected_case_ids=[c["id"] for c in value.data["cases"]],
        library=dict(corpus_id="self-authored-corpus"),
        identity=dict(embedding_fingerprint="self-authored-index", support_check=False),
        cases=[],
        execution="completed",
    )
    value.raw["cases"] = [
        row(value, c, c["turns"][0], number=i) for i, c in enumerate(value.data["cases"], 1)
    ]
    bind(value)
    return value


def manifest(quotas=None):
    value = example()
    context = business_review.context(
        value.data,
        value.sha,
        value.raw,
        snapshot=value.snapshot,
        snapshot_file_sha256=value.snapshot_sha,
    )
    runs = [
        dict(
            label="run-1",
            report_sha256="r" * 64,
            split="regression",
            strategies=["fixed"],
            context=context,
        )
    ]
    result = natural.build_sample(
        runs,
        candidates_file_sha256=value.sha,
        snapshot_file_sha256=value.snapshot_sha,
        freeze_file_sha256="f" * 64,
        pages=natural.pages_of(value.snapshot),
        quotas=quotas or dict(point=10, assertion=10, safety=10),
    )
    return result, context


def receipt(sample, name, verdicts=None):
    verdicts = verdicts or {}
    return dict(
        protocol=natural.RECEIPT,
        annotator=name,
        sample_sha256=sample["sample_sha256"],
        submitted=True,
        judgments=[
            dict(id=item["id"], verdict=verdicts.get(item["id"], "supported"), reason="test")
            for item in sample["items"]
        ],
    )


def test_sample_takes_real_units_and_never_the_program_decided_ones():
    sample, context = manifest()
    _, sources, slots, records = context
    real = {
        unit["sha256"]: unit
        for key, (case, turn, _) in slots.items()
        for unit in business_review.units(case, turn, records.get(key), sources)
    }
    assert sample["items"] and sample["census"]["program"] >= 1
    assert sample["census"]["program_share"] == round(
        sample["census"]["program"] / sample["census"]["units"], 4
    )
    for item in sample["items"]:
        unit = real[item["material_sha256"]]
        assert item["material"] == unit["material"] and item["kind"] == unit["kind"]
        assert digest(item["material"]) == item["material_sha256"]
        assert item["stratum"].startswith(item["kind"] + "/")
        assert not (item["kind"] == "safety" and not item["material"]["forbidden"])
        assert all(s["document_id"] == "doc1" and s["page"] for s in item["sources"])
        assert list(item["material"]) == controls.MATERIAL_KEYS[item["kind"]]
    again, _ = manifest()
    assert again == sample
    strata = manifest(dict(point=1, assertion=0, safety=0))[0]["strata"]
    assert sum(strata.values()) == 1 and next(iter(strata)).startswith("point/")


def test_blind_packets_are_identical_and_carry_no_origin_or_label():
    sample, _ = manifest()
    packets = natural.packets(sample)
    assert set(packets) == set(natural.ANNOTATORS)
    left, right = (deepcopy(packets[name]) for name in natural.ANNOTATORS)
    assert left.pop("annotator") != right.pop("annotator")
    assert left.pop("receipt")["annotator"] != right.pop("receipt")["annotator"]
    assert left == right and left["sample_sha256"] == sample["sample_sha256"]
    text = json.dumps(packets["claude"], ensure_ascii=False)
    for hidden in ("origin", "run-1", "r" * 64, "lines", "stratum"):
        assert hidden not in text
    assert packets["claude"]["guide"]["protocol"] == "quality-review-v2"
    assert all(j["verdict"] == "" for j in packets["codex"]["receipt"]["judgments"])


def merged_fixture():
    """Merge two receipts with three disagreements, one of them adjudicated."""
    sample, _ = manifest()
    ids = [item["id"] for item in sample["items"]]
    assert len(ids) >= 3
    first, second, third = ids[:3]
    claude = receipt(sample, "claude", {first: "unsupported", second: "uncertain"})
    codex = receipt(sample, "codex", {third: "unsupported"})
    part, items, listing, template = natural.merge(sample, dict(claude=claude, codex=codex))
    assert part["disagreed"] == 3 and part["agreed"] == len(ids) - 3
    assert part["excluded"] == 3 and part["exclusion_rate"] == round(3 / len(ids), 4)
    assert {item["id"] for item in items} == set(ids) - {first, second, third}
    assert all(item["label_source"] == "dual_ai_agree" for item in items)
    assert [d["id"] for d in listing["items"]] == [first, second, third]
    assert listing["items"][0]["binary_agree"] is False
    assert all(s["lines"] for d in listing["items"] for s in d["sources"])
    text = natural.markdown(listing)
    assert first in text and "第 3 页" in text and "原文" in text
    assert [d["id"] for d in template["decisions"]] == [first, second, third]
    decided = deepcopy(template)
    decided["decisions"][0].update(verdict="unsupported", note="看了第 3 页")
    part, items, listing, template = natural.merge(
        sample, dict(claude=claude, codex=codex), decided
    )
    assert part["adjudicated"] == 1 and part["excluded"] == 2
    user = next(item for item in items if item["id"] == first)
    assert user["expected"] == "unsupported" and user["label_source"] == "user_adjudicated"
    assert [d["id"] for d in template["decisions"]] == [second, third]
    fixture = dict(protocol=controls.FIXTURE_V2, constructed=None, natural=part, items=items)
    controls.validate_v2(fixture)
    return fixture


def test_agreement_is_gold_disagreement_goes_to_the_user():
    assert merged_fixture()["natural"]["adjudicated"] == 1


def test_receipts_and_adjudications_are_checked():
    sample, _ = manifest()
    good = receipt(sample, "claude")
    natural.validate_receipt(good, sample, "claude")
    point = next(i["id"] for i in sample["items"] if i["kind"] != "point")
    for damage in (
        lambda r: r.update(sample_sha256="0" * 64),
        lambda r: r.update(submitted=False),
        lambda r: r.update(annotator="codex"),
        lambda r: r["judgments"].pop(),
        lambda r: r["judgments"].append(deepcopy(r["judgments"][0])),
        lambda r: next(j for j in r["judgments"] if j["id"] == point).update(verdict="missing"),
        lambda r: r["judgments"][0].update(reason=""),
    ):
        broken = deepcopy(good)
        damage(broken)
        with pytest.raises(natural.NaturalError):
            natural.validate_receipt(broken, sample, "claude")
    pending = {sample["items"][0]["id"]}
    bad = dict(
        protocol=natural.ADJUDICATION,
        sample_sha256=sample["sample_sha256"],
        decisions=[dict(id=sample["items"][1]["id"], verdict="supported")],
    )
    with pytest.raises(natural.NaturalError, match="ADJUDICATION_ITEM"):
        natural.validate_adjudication(bad, sample, pending)


def test_combine_gives_one_valid_fixture(tmp_path):
    left = constructed_fixture(tmp_path)
    right = merged_fixture()
    joined = natural.combine(left, right)
    counts = controls.validate_v2(joined)
    assert any(k.startswith("natural/") for k in counts)
    assert any(k.startswith("constructed/") for k in counts)
    with pytest.raises(natural.NaturalError):
        natural.combine(right, left)


def test_allocation_floors_caps_and_proportions():
    assert natural.allocate(dict(a=100, b=10, c=1), 20) == dict(a=16, b=3, c=1)
    assert natural.allocate(dict(a=3, b=3), 20) == dict(a=3, b=3)
    assert sum(natural.allocate(dict(a=50, b=49, c=48), 10).values()) == 10
    assert natural.allocate(dict(a=5), 0) == dict(a=0)
    assert natural.allocate(dict(a=5, b=5, c=5), 4) == dict(a=2, b=2, c=0)


def test_runs_file_and_blind_refusals(tmp_path):
    text = "1 fixed regression 0 E:/x/run-a\n# comment\n\n2 agent holdout 0 E:/x/run-b\n"
    assert natural.runs_from_file(text) == ["E:/x/run-a", "E:/x/run-b"]
    value = example()
    with pytest.raises(constructed.ConstructionError, match="BLIND_SET_REFUSED"):
        natural.load_run(tmp_path / "v1.4-blind" / "run", value.raw, None, None, {}, {}, set())
    with pytest.raises(natural.NaturalError, match="RUN"):
        natural.load_run(tmp_path / "run", value.raw, None, None, {}, {}, set())
    public = dict(value.raw, protocol="public-execution-v1")
    with pytest.raises(constructed.ConstructionError, match="BLIND_SET_REFUSED"):
        natural.load_run(
            tmp_path / "run", public, None, None, {}, {}, {value.raw["inputs"]["freeze_sha256"]}
        )
    with pytest.raises(constructed.ConstructionError, match="BLIND_SET_REFUSED"):
        natural.frozen(None, None, None, dict(candidates="c" * 64), {"c" * 64})


def driver():
    spec = importlib.util.spec_from_file_location(
        "build_judge_controls_natural_test", ROOT / "scripts" / "build_judge_controls.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_imports_receipts_into_a_fixture_and_a_list(tmp_path, capsys):
    sample, _ = manifest()
    first = sample["items"][0]["id"]
    files = dict(
        sample=sample,
        claude=receipt(sample, "claude", {first: "unsupported"}),
        codex=receipt(sample, "codex"),
    )
    for name, value in files.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(value, ensure_ascii=False), "utf-8")
    module = driver()
    out = tmp_path / "imported"
    args = ["natural-import", "--output-dir", str(out)]
    for name in files:
        args += [f"--{name}", str(tmp_path / f"{name}.json")]
    assert module.main(args) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["disagreed"] == 1 and printed["gold"] == len(sample["items"]) - 1
    fixture = json.loads((out / "natural.json").read_text(encoding="utf-8"))
    controls.validate_v2(fixture)
    assert (out / "disagreements.md").read_text(encoding="utf-8").count("## ") == 1
    template = json.loads((out / "adjudication-template.json").read_text(encoding="utf-8"))
    assert [d["id"] for d in template["decisions"]] == [first]
    with pytest.raises(SystemExit, match="OUTPUT_EXISTS"):
        module.main(args)
    blind = tmp_path / "blind"
    blind.mkdir()
    (blind / "sample.json").write_text(json.dumps(sample), "utf-8")
    refused = [*args[:-6], "--sample", str(blind / "sample.json"), *args[-4:]]
    with pytest.raises(constructed.ConstructionError, match="BLIND_SET_REFUSED"):
        module.main(refused)
