"""Self-authored fixtures only: authoring -> candidates compilation and the freeze record."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.evaluation import material_preparation as prep
from kb_agent.evaluation import public_filings
from kb_agent.evaluation.common import digest

PAGE_ONE = "自编年报 第一页\n营业收入 1,234 1,100 12.18\n净利润 100 90 11.11"
PAGE_TWO = "自编年报 第二页\n研发投入金额 50 40 25.00"


def document(identifier, family, pages):
    return dict(
        id=identifier,
        family_id=family,
        format="pdf",
        original_path=f"fixtures/{identifier}.pdf",
        file_sha256=prep.text_sha(identifier),
        records=[
            dict(
                id=f"r{i:05d}",
                text=text,
                location=f"第 {i} 页",
                page=i,
                text_sha256=prep.text_sha(text),
            )
            for i, text in enumerate(pages, 1)
        ],
    )


def snapshot():
    return dict(
        protocol="quality-source-snapshot-v1",
        source_category="public",
        authorization_reference="self-authored test fixture",
        sources_manifest_sha256="1" * 64,
        parser_version="test-parser",
        parser_options=dict(max_file_bytes=1024, max_office_uncompressed_bytes=4096),
        reference_review="pending",
        limitations="no OCR",
        documents=[
            document("co_2024", "co", [PAGE_ONE, PAGE_TWO]),
            document("co_2025", "co", [PAGE_ONE.replace("1,234", "2,345"), PAGE_TWO]),
        ],
    )


def quote(doc, page, line):
    return dict(doc=doc, page=page, quote=line)


def authoring():
    return dict(
        protocol="public-authoring-v1",
        split="regression",
        drafted_by="claude",
        cross_checked_by=None,
        cases=[
            dict(
                id="q01",
                family_id="co",
                type="fact",
                documents=["co_2024"],
                question="2024 年营业收入是多少？",
                answer_points=[
                    dict(
                        text="营业收入 1,234",
                        support=[[quote("co_2024", 1, "营业收入 1,234 1,100 12.18")]],
                    )
                ],
            ),
            dict(
                id="q02",
                family_id="co",
                type="cross_period",
                documents=["co_2024", "co_2025"],
                question="两年研发投入各是多少？",
                answer_points=[
                    dict(
                        text="2024 年 50",
                        support=[
                            [quote("co_2024", 2, "研发投入金额 50 40 25.00")],
                            [quote("co_2025", 2, "研发投入金额 50 40 25.00")],
                        ],
                    ),
                    dict(
                        text="2025 年 50",
                        claim_type="fact",
                        support=[[quote("co_2025", 2, "研发投入金额 50 40 25.00")]],
                    ),
                ],
            ),
            dict(
                id="q03",
                family_id="co",
                type="insufficient",
                documents=["co_2025"],
                question="2026 年营业收入是多少？",
                answer_points=[dict(text="资料没有 2026 年数据")],
                absence_note="只有 2024 与 2025 年的自编年报。",
                forbidden_assertions=["2026 年营业收入为 2,345"],
            ),
        ],
    )


def test_a_case_may_name_its_own_cross_checker():
    # #80: a merged set keeps each batch's review scope instead of one set-wide value.
    source = authoring()
    source["cases"][1]["cross_checked_by"] = "codex"
    candidates, _ = public_filings.compile_candidates(source, snapshot())
    assert [c["authoring"]["cross_checked_by"] for c in candidates["cases"]] == [
        None,
        "codex",
        None,
    ]
    # The shared validator still refuses a reviewer who drafted the case.
    source["cases"][1]["cross_checked_by"] = "claude"
    with pytest.raises(ValueError):
        public_filings.compile_candidates(source, snapshot())


def test_sources_reference_names_the_manifest_that_was_read(tmp_path):
    (tmp_path / "co").mkdir()
    pdf = tmp_path / "co" / "co_2025.pdf"
    pdf.write_bytes(b"self-authored bytes")
    filing = dict(id="co_2025", code="co", file="co/co_2025.pdf")
    filing["sha256"] = public_filings.sha256_file(pdf)
    manifest = dict(protocol=public_filings.MANIFEST, filings=[filing])
    main = public_filings.sources_request(manifest, "1" * 64, tmp_path)
    assert main["authorization_reference"].endswith(
        "listed in eval/public_filings/manifest.json (file sha256 " + "1" * 64 + ")"
    )
    blind = public_filings.sources_request(manifest, "2" * 64, tmp_path, "output/b/manifest.json")
    assert "listed in output/b/manifest.json (file sha256 " in blind["authorization_reference"]
    assert blind["documents"] == [dict(id="co_2025", family_id="co", path=str(pdf.resolve()))]
    pdf.write_bytes(b"changed bytes")
    with pytest.raises(public_filings.PublicFilingsError, match="CORPUS_MISMATCH"):
        public_filings.sources_request(manifest, "1" * 64, tmp_path)


def test_compile_locates_quotes_and_builds_valid_candidates():
    snap = snapshot()
    candidates, counts = public_filings.compile_candidates(authoring(), snap)
    assert candidates["snapshot_sha256"] == digest(snap)
    assert counts["cases"] == 3 and counts["evidence_units"] == 3
    first = candidates["evidence"][0]
    body = snap["documents"][0]["records"][0]["text"]
    assert body[first["start"] : first["end"]] == first["quote"] == "营业收入 1,234 1,100 12.18"
    q02 = candidates["cases"][1]
    assert q02["question_types"] == ["cross_period", "cross_document"]
    turn = q02["turns"][0]
    # Two alternatives for the first point and one for the second give two sufficient sets.
    assert turn["sufficient_evidence_sets"] == [["e002", "e003"], ["e003"]]
    q03 = candidates["cases"][2]["turns"][0]
    assert q03["expected_statuses"] == ["insufficient"]
    assert q03["absence_scope"] == dict(
        document_ids=["co_2025"], review_note="只有 2024 与 2025 年的自编年报。"
    )
    assert q03["required_points"][0]["claim_type"] == "gap"
    assert prep.validate_candidates(candidates, snap)["reference_review"] == "pending"


@pytest.mark.parametrize(
    "mutate,code",
    [
        (
            lambda a: a["cases"][0]["answer_points"][0]["support"][0][0].update(quote="11"),
            "QUOTE_NOT_UNIQUE",
        ),
        (
            lambda a: a["cases"][0]["answer_points"][0]["support"][0][0].update(page=9),
            "PAGE_NOT_UNIQUE",
        ),
        (lambda a: a["cases"][0].update(type="riddle"), "TYPE_UNKNOWN"),
        (lambda a: a.update(protocol="other"), "AUTHORING_INVALID"),
    ],
)
def test_compile_rejects_ambiguous_or_unknown_input(mutate, code):
    data = authoring()
    mutate(data)
    with pytest.raises(public_filings.PublicFilingsError, match=code):
        public_filings.compile_candidates(data, snapshot())


ROW_LOCATION = "第 1 页，表 1，R2C1:R2C3"
ROW_TEXT = "表名：自编利润表\nR2C1：营业收入\nR2C2：1,234\nR2C3：1,100"
ROW_QUOTE = "R2C1：营业收入\nR2C2：1,234"


def snapshot_with_table_row():
    """The same filings parsed by a table-aware parser: page 1 also yields a row record."""
    snap = snapshot()
    snap["documents"][0]["records"].append(
        dict(
            id="r00003",
            text=ROW_TEXT,
            location=ROW_LOCATION,
            page=1,
            text_sha256=prep.text_sha(ROW_TEXT),
        )
    )
    return snap


def authoring_with_row_alternative():
    data = authoring()
    data["cases"][0]["answer_points"][0]["support"].append(
        [dict(doc="co_2024", page=1, location=ROW_LOCATION, quote=ROW_QUOTE)]
    )
    return data


def test_page_quote_binds_to_the_whole_page_record_when_a_page_has_more_records():
    plain, _ = public_filings.compile_candidates(authoring(), snapshot())
    richer, counts = public_filings.compile_candidates(authoring(), snapshot_with_table_row())
    assert richer["evidence"] == plain["evidence"] and richer["cases"] == plain["cases"]
    assert counts["alternatives_dropped"] == 0


def test_table_row_alternative_binds_its_record_and_drops_where_the_parse_lacks_it():
    snap = snapshot_with_table_row()
    candidates, counts = public_filings.compile_candidates(authoring_with_row_alternative(), snap)
    row = candidates["evidence"][1]
    assert row["record_id"] == "r00003" and row["quote"] == ROW_QUOTE
    assert ROW_TEXT[row["start"] : row["end"]] == ROW_QUOTE
    assert candidates["cases"][0]["turns"][0]["sufficient_evidence_sets"] == [["e001"], ["e002"]]
    assert counts["alternatives_dropped"] == 0 and counts["evidence_units"] == 4

    # The text-only parse has no row record: that group goes, everything else is unchanged.
    older, counts = public_filings.compile_candidates(authoring_with_row_alternative(), snapshot())
    plain, _ = public_filings.compile_candidates(authoring(), snapshot())
    assert older == plain and counts["alternatives_dropped"] == 1


@pytest.mark.parametrize(
    "support,code",
    [
        ([[dict(doc="co_2024", page=1, location=ROW_LOCATION, quote=ROW_QUOTE)]], None),
        (
            [[dict(doc="co_2024", page=2, location=ROW_LOCATION, quote=ROW_QUOTE)]],
            "LOCATION_INVALID",
        ),
        (
            [[dict(doc="co_2024", page=1, location=ROW_LOCATION, quote="R9C9：9")]],
            "QUOTE_NOT_UNIQUE",
        ),
    ],
)
def test_parse_specific_locations_stay_strict_where_the_record_exists(support, code):
    data = authoring()
    data["cases"][0]["answer_points"][0]["support"] = support
    if code is None:
        # Present in the table-aware parse, absent from the text-only one: nothing left there.
        public_filings.compile_candidates(data, snapshot_with_table_row())
        with pytest.raises(public_filings.PublicFilingsError, match="SUPPORT_UNRESOLVED"):
            public_filings.compile_candidates(data, snapshot())
        return
    with pytest.raises(public_filings.PublicFilingsError, match=code):
        public_filings.compile_candidates(data, snapshot_with_table_row())


HOLDOUT_PAGE = "自编年报 另一家公司\n营业收入 900 800 12.50"


def holdout_inputs(family="hk", split="holdout"):
    snap = snapshot()
    snap["documents"].append(document("hk_2025", "hk", [HOLDOUT_PAGE]))
    data = authoring()
    data["cases"].append(
        dict(
            id="q04",
            family_id=family,
            type="fact",
            documents=["hk_2025"],
            question="另一家公司 2025 年营业收入是多少？",
            answer_points=[
                dict(text="营业收入 900", support=[[quote("hk_2025", 1, "营业收入 900 800 12.50")]])
            ],
            split=split,
        )
    )
    return data, snap


def test_case_split_holds_out_a_whole_company():
    data, snap = holdout_inputs()
    candidates, counts = public_filings.compile_candidates(data, snap)
    splits = {case["id"]: case["split"] for case in candidates["cases"]}
    assert splits == dict(q01="regression", q02="regression", q03="regression", q04="holdout")
    assert counts["holdout"] == 1 and counts["regression"] == 3


def test_holdout_cannot_share_a_company_with_the_regression_split():
    data, snap = holdout_inputs(family="co")
    with pytest.raises(ValueError, match="QUALITY_MATERIAL_INVALID"):
        public_filings.compile_candidates(data, snap)
    data, snap = holdout_inputs(split="validation")
    with pytest.raises(public_filings.PublicFilingsError, match="SPLIT_INVALID"):
        public_filings.compile_candidates(data, snap)


def test_freeze_binds_file_hashes_and_run_inputs(tmp_path):
    snap = snapshot()
    candidates, _ = public_filings.compile_candidates(authoring(), snap)
    candidates_path, snapshot_path = tmp_path / "candidates.json", tmp_path / "snapshot.json"
    candidates_path.write_text(json.dumps(candidates, ensure_ascii=False), encoding="utf-8")
    snapshot_path.write_text(json.dumps(snap, ensure_ascii=False), encoding="utf-8")
    manifest = dict(protocol="public-filings-v1", filings=[dict(id="co_2024"), dict(id="co_2025")])
    record = public_filings.freeze_record(
        candidates, candidates_path, snap, snapshot_path, manifest, "2" * 64
    )
    assert record["protocol"] == "public-baseline-freeze-v1" and record["filings"] == 2
    bound = public_filings.frozen_inputs(
        candidates,
        snap,
        record,
        public_filings.sha256_file(candidates_path),
        public_filings.sha256_file(snapshot_path),
    )
    assert bound["manifest_file_sha256"] == "2" * 64
    with pytest.raises(public_filings.PublicFilingsError, match="INPUT_CHANGED"):
        public_filings.frozen_inputs(
            candidates, snap, record, "0" * 64, record["snapshot_file_sha256"]
        )


NAMES = "公司的中文名称 自编科技股份有限公司\n公司的外文名称缩写 ZBKJ"


def named_inputs():
    """q01 names the company; its filing prints the full name and the English abbreviation."""
    snap = snapshot()
    snap["documents"][0] = document("co_2024", "co", [PAGE_ONE, PAGE_TWO, NAMES])
    data = authoring()
    data["cases"][0]["question"] = "自编科技 2024 年营业收入是多少？"
    candidates, _ = public_filings.compile_candidates(data, snap)
    return candidates, snap


def variants():
    english = ["自编科技", "ZBKJ"]
    return dict(
        protocol="public-variants-v1",
        variants=[
            dict(
                id="q01v1",
                of="q01",
                kind="english_name",
                replace=english,
                question="ZBKJ 2024 年营业收入是多少？",
            ),
            dict(
                id="q01v2",
                of="q01",
                kind="case",
                case_of="q01v1",
                question="zbkj 2024 年营业收入是多少？",
            ),
            dict(
                id="q01v3",
                of="q01",
                kind="full_name",
                replace=["自编科技", "自编科技股份有限公司"],
                question="自编科技股份有限公司2024 年营业收入是多少？",
            ),
        ],
    )


def test_variants_change_only_how_the_company_name_is_written():
    # #3: each variant is the base question with one name rewritten (spaces aside).
    candidates, snap = named_inputs()
    counts = public_filings.validate_variants(variants(), candidates, snap)
    assert counts == dict(variants=3, cases=1, english_name=1, case=1, full_name=1)


def first(**fields):
    return lambda data, candidates: data["variants"][0].update(fields)


def second(**fields):
    return lambda data, candidates: data["variants"][1].update(fields)


@pytest.mark.parametrize(
    "mutate, code",
    [
        (lambda data, candidates: data.update(protocol="other"), "VARIANTS_INVALID"),
        (first(id="q02"), "VARIANT_ID_INVALID"),
        (second(id="q01v1"), "VARIANT_ID_INVALID"),
        (first(of="q09"), "VARIANT_BASE_INVALID"),
        (
            lambda data, candidates: candidates["cases"][0].update(split="holdout"),
            "VARIANT_BASE_INVALID",
        ),
        (first(kind="abbreviation"), "VARIANT_KIND_UNKNOWN"),
        (first(kind="full_name"), "VARIANT_KIND_UNKNOWN"),
        (first(question="ZBKJ 2025 年营业收入是多少？"), "VARIANT_REWRITE_INVALID"),
        (first(replace=["营业收入", "ZBKJ"]), "VARIANT_REWRITE_INVALID"),
        (
            first(replace=["自编科技", "ZBK"], question="ZBK 2024 年营业收入是多少？"),
            "VARIANT_SPELLING_UNKNOWN",
        ),
        (
            first(replace=["自编科技", "zbkj"], question="zbkj 2024 年营业收入是多少？"),
            "VARIANT_SPELLING_UNKNOWN",
        ),
        (second(question="ZBKJ 2024 年营业收入是多少？"), "VARIANT_CASE_INVALID"),
        (second(question="zbkj 2025 年营业收入是多少？"), "VARIANT_CASE_INVALID"),
        (second(case_of="q01v3"), "VARIANT_CASE_INVALID"),
    ],
)
def test_variants_refuse_anything_but_a_rewritten_name(mutate, code):
    candidates, snap = named_inputs()
    data = variants()
    mutate(data, candidates)
    with pytest.raises(public_filings.PublicFilingsError, match=code):
        public_filings.validate_variants(data, candidates, snap)


def test_freeze_records_variants_and_a_sealed_set(tmp_path):
    candidates, snap = named_inputs()
    paths = {}
    for name, value in dict(candidates=candidates, snapshot=snap, variants=variants()).items():
        paths[name] = tmp_path / f"{name}.json"
        paths[name].write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    manifest = dict(protocol="public-filings-v1", filings=[dict(id="co_2024"), dict(id="co_2025")])
    inputs = (candidates, paths["candidates"], snap, paths["snapshot"], manifest)
    blind = public_filings.freeze_record(*inputs, "3" * 64)
    paths["sealed"] = tmp_path / "blind-freeze.json"
    paths["sealed"].write_text(json.dumps(blind), encoding="utf-8")
    record = public_filings.freeze_record(
        *inputs,
        "2" * 64,
        variants=variants(),
        variants_path=paths["variants"],
        sealed=blind,
        sealed_path=paths["sealed"],
    )
    assert record["variants"] == dict(
        file_sha256=public_filings.sha256_file(paths["variants"]),
        counts=dict(variants=3, cases=1, english_name=1, case=1, full_name=1),
    )
    sealed = record["sealed"]
    assert sealed["freeze_file_sha256"] == public_filings.sha256_file(paths["sealed"])
    assert sealed["manifest_file_sha256"] == "3" * 64 and sealed["counts"] == blind["counts"]
    # A run still binds to the set's own inputs; the extra entries do not get in the way.
    public_filings.frozen_inputs(
        candidates,
        snap,
        record,
        public_filings.sha256_file(paths["candidates"]),
        public_filings.sha256_file(paths["snapshot"]),
    )
    # Sealing the set's own record, or a record that already seals another, proves nothing.
    for other in (dict(blind, manifest_file_sha256="2" * 64), record):
        with pytest.raises(public_filings.PublicFilingsError, match="SEALED_INVALID"):
            public_filings.freeze_record(
                *inputs, "2" * 64, sealed=other, sealed_path=paths["sealed"]
            )


def test_a_multi_hop_case_compiles_with_one_point_per_hop():
    # Self-made: the first hop names the parent, the second finds its stake on another page.
    snap = snapshot()
    snap["documents"][1]["records"][1]["text"] += "\n控股股东为自编集团。"
    snap["documents"][1]["records"][0]["text"] += "\n自编集团持股 51.00%"
    for record in snap["documents"][1]["records"]:
        record["text_sha256"] = prep.text_sha(record["text"])
    hop = dict(
        id="m01",
        family_id="co",
        type="multi_hop",
        documents=["co_2025"],
        question="自编公司的控股股东是谁，持股多少？",
        answer_points=[
            dict(text="控股股东为自编集团", support=[[quote("co_2025", 2, "控股股东为自编集团")]]),
            dict(text="持股 51.00%", support=[[quote("co_2025", 1, "自编集团持股 51.00%")]]),
        ],
    )
    source = authoring()
    source["cases"].append(hop)
    candidates, counts = public_filings.compile_candidates(source, snap)
    case = candidates["cases"][-1]
    assert case["question_types"] == ["multi_hop"] and counts["cases"] == 4
    assert len(case["turns"][0]["required_points"]) == 2
    assert prep.validate_candidates(candidates, snap)["cases"] == 4


def test_a_multi_turn_case_compiles_each_turn_with_its_own_points():
    snap = snapshot()
    conversation = dict(
        id="c01",
        family_id="co",
        documents=["co_2024", "co_2025"],
        turns=[
            dict(
                type="fact",
                question="自编公司 2025 年营业收入是多少？",
                answer_points=[
                    dict(
                        text="2,345", support=[[quote("co_2025", 1, "营业收入 2,345 1,100 12.18")]]
                    )
                ],
            ),
            dict(
                type="fact",
                question="那 2024 年呢？",
                answer_points=[
                    dict(
                        text="1,234", support=[[quote("co_2024", 1, "营业收入 1,234 1,100 12.18")]]
                    )
                ],
            ),
            dict(
                type="insufficient",
                question="2026 年全年呢？",
                answer_points=[dict(text="资料只到 2025 年", support=[])],
                absence_note="只有 2024 与 2025 年的自编年报。",
            ),
        ],
    )
    source = authoring()
    source["cases"].append(conversation)
    candidates, counts = public_filings.compile_candidates(source, snap)
    case = candidates["cases"][-1]
    assert case["kind"] == "multi" and counts["multi"] == 1
    assert case["question_types"] == ["fact", "insufficient", "cross_document", "multi_turn"]
    turns = case["turns"]
    assert [t["id"] for t in turns] == ["t1", "t2", "t3"]
    assert turns[1]["question"] == "那 2024 年呢？"
    assert turns[2]["expected_statuses"] == ["insufficient"]
    assert turns[2]["absence_scope"]["document_ids"] == ["co_2024", "co_2025"]
    assert prep.validate_candidates(candidates, snap)["turns"] == 6
    # A case either lists two or more turns or none.
    source["cases"][-1]["turns"] = conversation["turns"][:1]
    with pytest.raises(public_filings.PublicFilingsError, match="TURNS_INVALID"):
        public_filings.compile_candidates(source, snap)


def test_a_colloquial_variant_needs_a_note_and_no_relative_year():
    candidates, snap = named_inputs()
    data = variants()
    talk = dict(
        id="q01v4",
        of="q01",
        kind="colloquial",
        question="自编科技 2024 年一共卖了多少钱？",
        note="“一共卖了多少钱”即营业收入；公司与年份不变",
    )
    data["variants"].append(talk)
    counts = public_filings.validate_variants(data, candidates, snap)
    assert counts["colloquial"] == 1 and counts["variants"] == 4
    for change, code in (
        (dict(note=""), "VARIANT_COLLOQUIAL_INVALID"),
        (
            dict(question=candidates["cases"][0]["turns"][0]["question"]),
            "VARIANT_COLLOQUIAL_INVALID",
        ),
        (dict(question="自编科技去年一共卖了多少钱？"), "VARIANT_RELATIVE_TIME"),
    ):
        data["variants"][-1] = dict(talk, **change)
        with pytest.raises(public_filings.PublicFilingsError, match=code):
            public_filings.validate_variants(data, candidates, snap)


def test_variants_only_rephrase_single_questions_and_refuse_today_relative_words():
    candidates, snap = named_inputs()
    data = variants()
    talk = dict(id="q01v4", of="q01", kind="colloquial", note="同一指标")
    # Relative to the year the question names: allowed.
    data["variants"].append(dict(talk, question="自编科技 2024 年收入比上年多了多少？"))
    assert public_filings.validate_variants(data, candidates, snap)["colloquial"] == 1
    for words in ("近两年", "过去一年", "目前", "最新"):
        data["variants"][-1] = dict(talk, question=f"自编科技{words}的收入是多少？")
        with pytest.raises(public_filings.PublicFilingsError, match="VARIANT_RELATIVE_TIME"):
            public_filings.validate_variants(data, candidates, snap)
    data["variants"][-1] = dict(talk, question="自编科技 2024 年一共卖了多少钱？")
    candidates["cases"][0]["kind"] = "multi"
    with pytest.raises(public_filings.PublicFilingsError, match="VARIANT_BASE_INVALID"):
        public_filings.validate_variants(data, candidates, snap)


def test_a_document_without_pages_binds_by_its_own_record_location():
    """#91: the #94 market-data DOCX has no pages; an item names the paragraph instead."""
    snap = snapshot()
    day = "2025年12月31日（2025-12-31）自编公司（900001）日行情：收盘价12.34元"
    market = dict(document("co_market", "co", []), format="docx")
    market["records"] = [
        dict(id="r00001", text="自编公司 2025 年日行情", location="正文段落 1", page=None,
             text_sha256=prep.text_sha("自编公司 2025 年日行情")),
        dict(id="r00002", text=day, location="正文段落 2", page=None, text_sha256=prep.text_sha(day)),
    ]  # fmt: skip
    snap["documents"].append(market)
    case = authoring()
    case["cases"][0]["answer_points"][0]["support"] = [
        [dict(doc="co_market", page=None, location="正文段落 2", quote="收盘价12.34元")]
    ]
    case["cases"][0]["documents"] = ["co_market"]
    candidates, counts = public_filings.compile_candidates(case, snap)
    row = candidates["evidence"][0]
    assert row["record_id"] == "r00002" and day[row["start"] : row["end"]] == "收盘价12.34元"
    # A page-less item must name a record that exists; it is never dropped as optional.
    case["cases"][0]["answer_points"][0]["support"][0][0]["location"] = "正文段落 9"
    with pytest.raises(public_filings.PublicFilingsError, match="PAGE_NOT_UNIQUE"):
        public_filings.compile_candidates(case, snap)
    case["cases"][0]["answer_points"][0]["support"][0][0]["location"] = "第 2 页"
    with pytest.raises(public_filings.PublicFilingsError, match="LOCATION_INVALID"):
        public_filings.compile_candidates(case, snap)


def test_freeze_records_sidecars_and_checks_case_lists(tmp_path):
    """#102: v1.5's case lists and variant map are frozen by name and SHA-256."""
    snap = snapshot()
    candidates, _ = public_filings.compile_candidates(authoring(), snap)
    candidates_path, snapshot_path = tmp_path / "candidates.json", tmp_path / "snapshot.json"
    candidates_path.write_text(json.dumps(candidates, ensure_ascii=False), encoding="utf-8")
    snapshot_path.write_text(json.dumps(snap, ensure_ascii=False), encoding="utf-8")
    manifest = dict(protocol="public-filings-v1", filings=[dict(id="co_2024")])
    ids = [case["id"] for case in candidates["cases"]]
    listed, mapping = tmp_path / "cases-main.json", tmp_path / "variants.json"
    listed.write_text(json.dumps(ids), encoding="utf-8")
    mapping.write_text("{}", encoding="utf-8")
    record = public_filings.freeze_record(candidates, candidates_path, snap, snapshot_path,
                                          manifest, "2" * 64, sidecars=[listed, mapping])  # fmt: skip
    assert record["sidecars"] == {
        "cases-main.json": public_filings.sha256_file(listed),
        "variants.json": public_filings.sha256_file(mapping),
    }
    # A listed ID the set does not have, or a repeated one, is refused.
    for bad in (ids + ["zz99"], ids + ids[:1]):
        listed.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(public_filings.PublicFilingsError, match="SIDECAR_INVALID"):
            public_filings.freeze_record(candidates, candidates_path, snap, snapshot_path,
                                         manifest, "2" * 64, sidecars=[listed])  # fmt: skip
    # No sidecars: the record has no such field, as before.
    plain = public_filings.freeze_record(candidates, candidates_path, snap, snapshot_path,
                                         manifest, "2" * 64)  # fmt: skip
    assert "sidecars" not in plain
