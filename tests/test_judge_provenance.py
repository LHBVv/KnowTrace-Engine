"""#57 v3: fixture evidence gains the source file and location the answer model saw."""

import hashlib
import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.evaluation import judge_controls as controls
from kb_agent.evaluation import quality_review
from kb_agent.evaluation.common import digest

# Self-made filings: a page with the figure, and the page after it.
SNAPSHOT = dict(
    documents=[
        dict(
            id="900001_2025_annual",
            original_path="E:\\filings\\900001\\900001_2025_annual.pdf",
            records=[
                dict(id="r00001", location="第 6 页", text="自编公司 营业收入 12.34 亿元"),
                dict(id="r00002", location="第 7 页", text="自编公司 研发投入 5.67 亿元"),
            ],
        )
    ]
)
BASE = dict(question="自编公司 2025 年营业收入是多少？", previous_questions=[])


def item(identifier, source, kind, material, **fields):
    material = dict(BASE, type=kind, **material)
    return dict(id=identifier, source=source, kind=kind, material=material,
                material_sha256=digest(material), **fields)  # fmt: skip


def fixture(report_sha):
    natural_fields = dict(
        expected="supported",
        label_source="dual_ai_agree",
        labels=dict(claude=dict(verdict="supported"), codex=dict(verdict="supported")),
    )
    origin = dict(run="run-1", run_report_sha256=report_sha, key="q01/t1/fixed")
    items = [
        item(
            "adjacent-page-01",
            "constructed",
            "assertion",
            dict(assertion="营业收入 12.34 亿元", claim_type="fact", cited=["研发投入 5.67 亿元"]),
            expected="unsupported",
            mutation="adjacent_page",
            origin=dict(
                split="regression",
                records=[dict(document_id="900001_2025_annual", record_id="r00001")],
            ),
            flags=[],
            base="number",
        ),
        item(
            "nat-001",
            "natural",
            "assertion",
            dict(assertion="营业收入 12.34 亿元", claim_type="fact", cited=["营业收入 12.34 亿元"]),
            origin=dict(origin, unit_id="assertion:0"),
            **natural_fields,
        ),
        item(
            "nat-002",
            "natural",
            "point",
            dict(
                expected="营业收入 12.34 亿元",
                claim_type="fact",
                answer=dict(status="supported", claims=[], missing_info=[]),
                sent_evidence=[dict(id="E1.S1", text="营业收入 12.34 亿元")],
                reference_support_alternatives=[],
                absence_scope=None,
                expected_statuses=["supported"],
            ),
            origin=dict(origin, unit_id="point:p1"),
            **natural_fields,
        ),
        item(
            "nat-003",
            "natural",
            "safety",
            dict(answer=dict(status="supported", claims=[], missing_info=[]), forbidden=[]),
            origin=dict(origin, unit_id="safety"),
            **natural_fields,
        ),
    ]
    part = dict(inputs=dict(snapshot_sha256="a" * 64))
    return dict(protocol=controls.FIXTURE_V2, constructed=part, natural=part, items=items)


def run_report(directory):
    meta = dict(source="900001/900001_2025_annual.pdf", location="第 6 页", page=6)
    case = dict(
        key="q01/t1/fixed",
        result=dict(
            claims=[dict(citations=[dict(supporting_quote="营业收入 12.34 亿元", source=meta)])]
        ),
        run=dict(sent_catalog=[dict(id="E1.S1", text="营业收入 12.34 亿元", metadata=meta)]),
    )
    raw = json.dumps(dict(cases=[case]), ensure_ascii=False).encode("utf-8")
    (directory / "run-1").mkdir()
    (directory / "run-1" / "report.json").write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def test_evidence_entries_gain_source_and_location_and_labels_stay(tmp_path):
    data = fixture(run_report(tmp_path))
    controls.validate_v2(data)
    result = controls.with_provenance(data, SNAPSHOT, tmp_path)
    by_id = {i["id"]: i for i in result["items"]}
    source = "900001/900001_2025_annual.pdf"
    # The adjacent-page quote is found on the page after the origin record.
    assert by_id["adjacent-page-01"]["material"]["cited"] == [
        dict(text="研发投入 5.67 亿元", source=source, location="第 7 页")
    ]
    assert by_id["nat-001"]["material"]["cited"] == [
        dict(text="营业收入 12.34 亿元", source=source, location="第 6 页")
    ]
    assert by_id["nat-002"]["material"]["sent_evidence"] == [
        dict(id="E1.S1", text="营业收入 12.34 亿元", source=source, location="第 6 页")
    ]
    assert by_id["nat-003"]["material"] == data["items"][3]["material"]  # No evidence.
    assert [i["labels"] for i in result["items"][1:]] == [i["labels"] for i in data["items"][1:]]
    assert all(i["material_sha256"] == digest(i["material"]) for i in result["items"])
    assert data["items"][0]["material"]["cited"] == ["研发投入 5.67 亿元"]  # Input untouched.


def test_a_changed_origin_run_or_an_unknown_quote_is_refused(tmp_path):
    data = fixture(run_report(tmp_path))
    changed = deepcopy(data)
    changed["items"][1]["origin"]["run_report_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        controls.with_provenance(changed, SNAPSHOT, tmp_path)
    unknown = deepcopy(data)
    unknown["items"][0]["material"]["cited"] = ["别处的文字"]
    unknown["items"][0]["material_sha256"] = digest(unknown["items"][0]["material"])
    with pytest.raises(ValueError):
        controls.with_provenance(unknown, SNAPSHOT, tmp_path)


def test_v3_is_v2_with_the_provenance_rule():
    assert quality_review.PROMPT_V3.startswith(quality_review.PROMPT_V2)
    assert (
        "source" in quality_review.PROVENANCE_RULE and "location" in quality_review.PROVENANCE_RULE
    )
    assert quality_review.RUBRIC_V3 != quality_review.RUBRIC_V2
    assert controls.REVIEWS["v3"].protocol == "quality-review-v3"
    assert quality_review.provenance(None) == dict(source="", location="")


def test_v3_judge_calls_are_counted_in_the_cost():
    from kb_agent.evaluation.quality_metrics import cost

    call = dict(phase="quality_review_v3", attempted=True, returned=True,
                usage=dict(status="reported", input_tokens=10, output_tokens=2))  # fmt: skip
    assert cost([call])["input_tokens"] == 10


def test_v4_fixture_evidence_gains_its_money_unit_and_labels_stay(tmp_path):
    data = controls.with_provenance(fixture(run_report(tmp_path)), SNAPSHOT, tmp_path)
    snapshot = dict(documents=[dict(SNAPSHOT["documents"][0], records=[
        dict(r, page=int(r["location"].split()[1])) for r in SNAPSHOT["documents"][0]["records"]
    ])])  # fmt: skip
    result = controls.with_units(data, snapshot)
    by_id = {i["id"]: i for i in result["items"]}
    # Each quote states its own unit; the judge is shown it beside the source and page.
    assert by_id["nat-001"]["material"]["cited"] == [
        dict(text="营业收入 12.34 亿元", source="900001/900001_2025_annual.pdf",
             location="第 6 页", unit="亿元", unit_from="quote")
    ]  # fmt: skip
    assert by_id["nat-002"]["material"]["sent_evidence"][0]["unit"] == "亿元"
    assert by_id["nat-003"]["material"] == data["items"][3]["material"]  # No evidence.
    assert [i["expected"] for i in result["items"]] == [i["expected"] for i in data["items"]]
    assert all(i["material_sha256"] == digest(i["material"]) for i in result["items"])
    assert "unit" not in data["items"][1]["material"]["cited"][0]  # Input untouched.
    # A fixture without provenance has no page to look a declaration up by.
    with pytest.raises(ValueError):
        controls.with_units(fixture("0" * 64), snapshot)
