"""Synthetic preparation only: read-before-approval guards, exact spans and private output."""

import io
import json
import sys
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.config import LocalSettings
from kb_agent.evaluation import material_preparation as prep
from kb_agent.evaluation.common import digest, unique_quote_span
from kb_agent.ingestion.import_source import ImportFailure


def snapshot():
    body = "自编器材：仅校准有效时可借用。"
    return dict(
        protocol="quality-source-snapshot-v1",
        source_category="synthetic",
        authorization_reference="self-authored test fixture",
        sources_manifest_sha256="1" * 64,
        parser_version="test-parser",
        parser_options=dict(
            max_file_bytes=1024,
            max_office_uncompressed_bytes=4096,
        ),
        reference_review="pending",
        limitations="no OCR",
        documents=[
            dict(
                id="doc1",
                family_id="loan",
                format="md",
                original_path="self-authored.md",
                file_sha256="2" * 64,
                records=[
                    dict(
                        id="r00001",
                        text=body,
                        location="paragraph 1",
                        page=None,
                        text_sha256=prep.text_sha(body),
                    )
                ],
            )
        ],
    )


def candidates(snap):
    body = snap["documents"][0]["records"][0]["text"]
    return dict(
        protocol="quality-candidates-v1",
        snapshot_sha256=digest(snap),
        evidence=[
            dict(
                id="e1",
                document_id="doc1",
                record_id="r00001",
                quote=body,
                quote_sha256=prep.text_sha(body),
                start=0,
                end=len(body),
            )
        ],
        cases=[
            dict(
                id="c1",
                family_id="loan",
                split="regression",
                kind="single",
                question_types=["condition_negation"],
                document_ids=["doc1"],
                document_formats=["md"],
                authoring=dict(drafted_by="synthetic_fixture", cross_checked_by=None),
                turns=[
                    dict(
                        id="t1",
                        question="自编器材什么情况下可借用？",
                        expected_statuses=["supported"],
                        required_points=[
                            dict(
                                id="p1",
                                text="校准有效才可借用",
                                support_alternatives=[["e1"]],
                                claim_type="fact",
                                critical=True,
                            )
                        ],
                        sufficient_evidence_sets=[["e1"]],
                        forbidden_assertions=[],
                        absence_scope=None,
                    )
                ],
            )
        ],
    )


def request(paths):
    return dict(
        protocol="quality-sources-v1",
        source_category="synthetic",
        authorization_reference="self-authored fixtures",
        documents=[
            dict(id=f"doc{i}", family_id="loan", path=str(p)) for i, p in enumerate(paths, 1)
        ],
    )


def test_all_paths_checked_before_any_parser_read_or_hash(tmp_path):
    selected = tmp_path / "selected.md"
    selected.write_text("synthetic source body", encoding="utf-8")
    unsafe = tmp_path / ".env.docx"
    data = request([selected, unsafe])
    with (
        patch.object(prep, "parse_source") as parse,
        pytest.raises(ImportFailure, match="IMPORT_SOURCE_PATH_INVALID"),
    ):
        prep.snapshot_sources(
            data,
            settings=LocalSettings(),
            manifest_sha256="1" * 64,
            directory=tmp_path / "never-created",
        )
    parse.assert_not_called()
    assert not (tmp_path / "never-created").exists()


@pytest.mark.parametrize("change", ["quote", "offset", "body_hash"])
def test_exact_quote_and_snapshot_binding_reject_tampering(change):
    snap = snapshot()
    data = candidates(snap)
    assert prep.validate_candidates(data, snap)["reference_review"] == "pending"
    if change == "quote":
        data["evidence"][0]["quote"] = data["evidence"][0]["quote"].replace("：", ":")
        data["evidence"][0]["quote_sha256"] = prep.text_sha(data["evidence"][0]["quote"])
    elif change == "offset":
        data["evidence"][0]["start"] = True
    else:
        snap["documents"][0]["records"][0]["text"] += "changed"
    with pytest.raises(ValueError, match="QUALITY_MATERIAL_INVALID"):
        prep.validate_candidates(data, snap)


def test_explicit_offset_disambiguates_repeated_quote_and_does_not_align_whitespace():
    assert unique_quote_span("aaa", "aa") is None
    assert unique_quote_span("a\nb", "a b") is None
    snap = snapshot()
    record = snap["documents"][0]["records"][0]
    quote = record["text"]
    record["text"] = quote + "\n" + quote
    record["text_sha256"] = prep.text_sha(record["text"])
    data = candidates(snap)
    data["evidence"][0].update(
        quote=quote,
        quote_sha256=prep.text_sha(quote),
        start=len(quote) + 1,
        end=len(record["text"]),
    )
    assert prep.validate_candidates(data, snap)["evidence_units"] == 1


@pytest.mark.parametrize("same_raw", [True, False])
def test_same_original_or_reformatted_body_cannot_leak_into_holdout(same_raw):
    snap = snapshot()
    other = deepcopy(snap["documents"][0])
    other.update(id="doc2", family_id="different", original_path="copy.md")
    if not same_raw:
        other["file_sha256"] = "3" * 64
    snap["documents"].append(other)
    data = candidates(snap)
    c = deepcopy(data["cases"][0])
    c.update(id="c2", family_id="different", split="holdout", document_ids=["doc2"])
    c["turns"][0]["required_points"][0]["support_alternatives"] = [["e2"]]
    c["turns"][0]["sufficient_evidence_sets"] = [["e2"]]
    e = deepcopy(data["evidence"][0])
    e.update(id="e2", document_id="doc2")
    data["evidence"].append(e)
    data["cases"].append(c)
    with pytest.raises(ValueError, match="QUALITY_MATERIAL_INVALID"):
        prep.validate_candidates(data, snap)


def test_business_candidates_require_real_drafting_identity():
    snap = snapshot()
    snap["source_category"] = "business"
    data = candidates(snap)
    with pytest.raises(ValueError, match="QUALITY_MATERIAL_INVALID"):
        prep.validate_candidates(data, snap)
    data["cases"][0]["authoring"]["drafted_by"] = "claude"
    assert prep.validate_candidates(data, snap)["reference_review"] == "pending"


def test_snapshot_records_use_their_own_bound_without_expanding_case_limits():
    snap = snapshot()
    template = snap["documents"][0]["records"][0]
    rows = []
    for i in range(1, 1002):
        body = template["text"] + str(i)
        rows.append(dict(template, id=f"r{i:05d}", text=body, text_sha256=prep.text_sha(body)))
    snap["documents"][0]["records"] = rows
    data = candidates(snap)
    last = rows[-1]
    data["evidence"][0].update(
        record_id=last["id"],
        quote=last["text"],
        quote_sha256=last["text_sha256"],
        end=len(last["text"]),
    )
    assert prep.validate_candidates(data, snap)["evidence_units"] == 1
    with pytest.raises(ValueError):
        prep.keyed(rows)  # Existing cases/documents remain bounded to 1000 by default.
    snap["documents"][0]["records"] = rows * 10
    with pytest.raises(ValueError):
        prep.validate_snapshot(snap)


def test_absence_question_requires_explicit_scope_and_stays_pending():
    snap = snapshot()
    data = candidates(snap)
    data["evidence"] = []
    case = data["cases"][0]
    case["question_types"] = ["insufficient"]
    turn = case["turns"][0]
    turn.update(
        question="自编器材的押金是多少？",
        expected_statuses=["insufficient"],
        sufficient_evidence_sets=[],
    )
    turn["required_points"][0].update(
        text="这份快照没有押金金额，待两位AI核查范围",
        support_alternatives=[],
        claim_type="gap",
    )
    with pytest.raises(ValueError, match="QUALITY_MATERIAL_INVALID"):
        prep.validate_candidates(data, snap)
    turn["absence_scope"] = dict(document_ids=["doc1"], review_note="核查全文；解析遗漏另验")
    result = prep.validate_candidates(data, snap)
    assert result["reference_review"] == "pending" and result["turns"] == 1


def test_cli_real_synthetic_parser_freezes_identity_and_only_prints_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(prep, "ROOT", tmp_path)
    # The Git layout is not under test: the output roots come from ROOT alone.
    monkeypatch.setattr(prep, "main_checkout", lambda: tmp_path)
    settings = LocalSettings()
    original = tmp_path / "private-name.txt"
    body = "唯一自编正文标记：校准有效才可借用。"
    original.write_text(body, encoding="utf-8")
    sources = tmp_path / "sources.json"
    sources.write_text(json.dumps(request([original]), ensure_ascii=False), encoding="utf-8")
    output = tmp_path / "output" / "snapshot1"
    out, err = io.StringIO(), io.StringIO()
    with (
        patch.object(prep, "load_settings", return_value=settings),
        patch.object(
            sys,
            "argv",
            [
                "prepare",
                "snapshot",
                "--sources",
                str(sources),
                "--config",
                "synthetic.toml",
                "--output",
                str(output),
            ],
        ),
    ):
        assert prep.main(protocol_stream=out, diagnostic_stream=err) == 0
    snap = json.loads((output / "snapshot.json").read_text(encoding="utf-8"))
    assert snap["documents"][0]["original_path"] == str(original)
    record = snap["documents"][0]["records"][0]
    assert record["text"] == body and record["id"] == "r00001"
    assert "source_path" not in record and "source_id" not in record
    assert snap["documents"][0]["file_sha256"] == prep.text_sha(body)
    assert json.loads(out.getvalue()) == {
        "execution": "sources_registered",
        "documents": 1,
        "records": 1,
        "formats": {"txt": 1},
    }
    assert body not in out.getvalue() + err.getvalue()
    assert original.name not in out.getvalue() + err.getvalue()
    # No reuse/overwrite of the output directory, and no original exception leaks.
    with (
        patch.object(prep, "load_settings", return_value=settings),
        patch.object(
            sys,
            "argv",
            [
                "prepare",
                "snapshot",
                "--sources",
                str(sources),
                "--config",
                "synthetic.toml",
                "--output",
                str(output),
            ],
        ),
    ):
        assert prep.main(protocol_stream=out, diagnostic_stream=err) == 1
    assert original.name not in out.getvalue() + err.getvalue()


def test_cli_check_reads_explicit_snapshot_and_prints_no_question(tmp_path, monkeypatch):
    monkeypatch.setattr(prep, "ROOT", tmp_path)
    # The Git layout is not under test: the output roots come from ROOT alone.
    monkeypatch.setattr(prep, "main_checkout", lambda: tmp_path)
    settings = LocalSettings()
    snap = snapshot()
    data = candidates(snap)
    snap_path, data_path = tmp_path / "snapshot.json", tmp_path / "candidates.json"
    for p, value in ((snap_path, snap), (data_path, data)):
        p.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    output = tmp_path / "output" / "checked"
    out, err = io.StringIO(), io.StringIO()
    argv = [
        "prepare",
        "check",
        "--snapshot",
        str(snap_path),
        "--dataset",
        str(data_path),
        "--config",
        "synthetic.toml",
        "--output",
        str(output),
    ]
    with (
        patch.object(prep, "load_settings", return_value=settings),
        patch.object(sys, "argv", argv),
    ):
        assert prep.main(protocol_stream=out, diagnostic_stream=err) == 0
    result = json.loads((output / "registration.json").read_text(encoding="utf-8"))
    assert result["model_calls"] == 0 and result["acceptance"] == "pending"
    assert data["cases"][0]["turns"][0]["question"] not in out.getvalue() + err.getvalue()


def test_public_category_is_authored_like_business_material():
    snap = snapshot()
    snap["source_category"] = "public"
    assert prep.validate_snapshot(snap)
    data = candidates(snap)
    data["cases"][0]["question_types"] = ["cross_period"]
    with pytest.raises(ValueError, match="QUALITY_MATERIAL_INVALID"):
        prep.validate_candidates(data, snap)  # a fixture identity cannot draft public questions
    data["cases"][0]["authoring"]["drafted_by"] = "claude"
    assert prep.validate_candidates(data, snap)["reference_review"] == "pending"
    snap["source_category"] = "private"
    with pytest.raises(ValueError, match="QUALITY_MATERIAL_INVALID"):
        prep.validate_snapshot(snap)
