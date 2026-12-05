"""Self-authored fixtures only: library mapping, frozen inputs, unknown handling and roots."""

import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.evaluation import business
from kb_agent.evaluation import material_preparation as prep
from kb_agent.evaluation.common import digest
from kb_agent.evaluation.quality_metrics import (
    context_precision,
    cost,
    point_alternatives,
    point_rank,
)
from kb_agent.grounding.support_check import VERSION

PAGES = ["目录", "目录", "自编器材：仅校准有效时可借用。"]
BODY = PAGES[2]


def snapshot():
    return dict(
        protocol="quality-source-snapshot-v1",
        source_category="synthetic",
        authorization_reference="self-authored test fixture",
        sources_manifest_sha256="1" * 64,
        parser_version="test-parser",
        parser_options=dict(max_file_bytes=1024, max_office_uncompressed_bytes=4096),
        reference_review="pending",
        limitations="no OCR",
        documents=[
            dict(
                id="doc1",
                family_id="loan",
                format="md",
                original_path="fixtures/self-authored.md",
                file_sha256="2" * 64,
                records=[
                    dict(
                        id=f"r{i:05d}",
                        text=text,
                        location=f"第 {i} 页",
                        page=i,
                        text_sha256=prep.text_sha(text),
                    )
                    for i, text in enumerate(PAGES, 1)
                ],
            )
        ],
    )


def turn(question, statuses, points, groups, scope=None):
    return dict(
        id="t1",
        question=question,
        expected_statuses=statuses,
        required_points=points,
        sufficient_evidence_sets=groups,
        forbidden_assertions=[],
        absence_scope=scope,
    )


def case(identifier, types, value):
    return dict(
        id=identifier,
        family_id="loan",
        split="regression",
        kind="single",
        question_types=types,
        document_ids=["doc1"],
        document_formats=["md"],
        authoring=dict(drafted_by="synthetic_fixture", cross_checked_by=None),
        turns=[value],
    )


def candidates(snap):
    point = dict(
        id="p1",
        text="校准有效才可借用",
        support_alternatives=[["e1"]],
        claim_type="fact",
        critical=True,
    )
    gap = dict(
        id="p1", text="资料未写费用", support_alternatives=[], claim_type="gap", critical=True
    )
    scope = dict(document_ids=["doc1"], review_note="自编资料只写借用条件。")
    return dict(
        protocol="quality-candidates-v1",
        snapshot_sha256=digest(snap),
        evidence=[
            dict(
                id="e1",
                document_id="doc1",
                record_id="r00003",
                quote=BODY,
                quote_sha256=prep.text_sha(BODY),
                start=0,
                end=len(BODY),
            )
        ],
        cases=[
            case(
                "c1",
                ["condition_negation"],
                turn("什么情况下可借用？", ["supported"], [point], [["e1"]]),
            ),
            case(
                "c2", ["insufficient"], turn("借用费用多少？", ["insufficient"], [gap], [], scope)
            ),
            case("c3", ["fact"], turn("可借用的前提是什么？", ["supported"], [point], [["e1"]])),
        ],
    )


def library(pages=PAGES):
    return [
        dict(
            source_id="s1",
            location=f"第 {i} 页",
            doc_id="d1",
            document_revision=1,
            position_id=f"p{i}",
            source_path="E:/library-sources/self-authored.md",
            source_type="local",
            page=i,
            text=text,
        )
        for i, text in enumerate(pages, 1)
    ]


def test_repeated_pages_map_by_location_and_rebuild_from_digests_only():
    snap = snapshot()
    mapping = business.RecordMap(snap, library())
    assert {k: (v["record_id"]) for k, v in mapping.records.items()} == {
        ("s1", "第 1 页"): "r00001",
        ("s1", "第 2 页"): "r00002",
        ("s1", "第 3 页"): "r00003",
    }
    manifest = mapping.manifest()
    assert all("text" not in row for row in manifest)
    assert business.RecordMap.from_manifest(snap, manifest).records == mapping.records
    manifest[2]["text_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="BUSINESS_EVALUATION_INVALID"):
        business.RecordMap.from_manifest(snap, manifest)


@pytest.mark.parametrize(
    "records",
    [
        library(["目录", "目录", "自编器材：校准有效时可借用。"]),
        library()[:2],
        [dict(row, source_path="E:/other.md") for row in library()],
    ],
)
def test_text_drift_missing_page_or_other_file_never_maps(records):
    with pytest.raises(ValueError):
        business.RecordMap(snapshot(), records)


def test_distractor_files_are_kept_apart_and_cover_no_evidence():
    """#85: a larger library holds files outside the snapshot; they never carry gold."""
    snap = snapshot()
    other = [
        dict(row, source_id="s9", doc_id="d9", source_path="E:/library-sources/other.md")
        for row in library()
    ]
    with pytest.raises(ValueError):
        business.RecordMap(snap, library() + other)
    mapping = business.RecordMap(snap, library() + other, distractors=True)
    assert len(mapping.records) == 3 and len(mapping.distractors) == 3
    assert set(mapping.distractors.values()) == {"other.md"}
    with pytest.raises(ValueError):  # Every snapshot record must still be in the library.
        business.RecordMap(snap, library()[:2] + other, distractors=True)
    sources = business.BusinessSources(mapping, candidates(snap)["evidence"])
    fields = ("source_id", "location", "doc_id", "document_revision", "position_id", "source_path")
    distractor = dict(text=BODY, metadata={k: other[2][k] for k in fields})
    assert sources.coverage([distractor]) == set()
    gold = dict(text=BODY, metadata={k: library()[2][k] for k in fields})
    assert sources.coverage([distractor, gold]) == {"e1"}
    # Offline replays rebuild the distractor keys from the run report (no text kept).
    listed = mapping.distractor_manifest()
    assert {row["source_file"] for row in listed} == {"other.md"} and len(listed) == 3
    assert all("text" not in row for row in listed)
    replayed = business.RecordMap.from_manifest(snap, mapping.manifest(), listed)
    assert replayed.distractors == mapping.distractors
    replay = business.BusinessSources(replayed, candidates(snap)["evidence"])
    assert replay.coverage([distractor, gold]) == {"e1"}
    with pytest.raises(ValueError):  # Without the list a distractor row cannot be placed.
        business.BusinessSources(
            business.RecordMap.from_manifest(snap, mapping.manifest()), candidates(snap)["evidence"]
        ).coverage([distractor])
    with pytest.raises(ValueError):  # A listed key may not shadow a snapshot record.
        business.RecordMap.from_manifest(
            snap,
            mapping.manifest(),
            [
                dict(
                    listed[0],
                    source_id=library()[0]["source_id"],
                    location=library()[0]["location"],
                )
            ],
        )


def test_table_rows_past_ten_thousand_records_map_when_the_snapshot_holds_them():
    snap, names = snapshot(), ("doc1", "doc2")
    rows = {
        name: [
            dict(
                id=f"r{i:05d}",
                text=f"{name} 自编表格第 {i} 行",
                location=f"第 1 页，表 1，R{i}C1:R{i}C2",
            )
            for i in range(1, 5002)
        ]
        for name in names
    }
    snap["documents"] = [
        dict(
            snap["documents"][0],
            id=name,
            original_path=f"fixtures/{name}.md",
            records=[
                dict(row, page=1, text_sha256=prep.text_sha(row["text"])) for row in rows[name]
            ],
        )
        for name in names
    ]
    records = [
        dict(
            library()[0],
            source_id=name,
            location=row["location"],
            position_id=f"{name}-{row['id']}",
            source_path=f"E:/library-sources/{name}.md",
            text=row["text"],
        )
        for name in names
        for row in rows[name]
    ]
    assert len(business.RecordMap(snap, records).records) == 10002
    with pytest.raises(ValueError):
        business.RecordMap(snap, records[:-1])


def test_later_chunks_of_a_long_table_row_count_after_their_repeated_context():
    prefix = "表名：自编器材表\n候选表头（未人工确认）：C1：项目；C2：规则\n"
    text = prefix + "R2C1：自编器材\nR2C2：" + "；".join(f"第{n}条借用规则" for n in range(1, 31))
    location = "第 1 页，表 1，R2C1:R2C2"
    snap = snapshot()
    snap["documents"][0]["records"] = [
        dict(id="r00001", text=text, location=location, page=1, text_sha256=prep.text_sha(text))
    ]
    record = dict(library()[0], location=location, text=text, context_prefix=prefix)
    quote = "第28条借用规则"
    start = text.index(quote)
    sources = business.BusinessSources(
        business.RecordMap(snap, [record]),
        [
            dict(
                id="e1",
                document_id="doc1",
                record_id="r00001",
                quote=quote,
                quote_sha256=prep.text_sha(quote),
                start=start,
                end=start + len(quote),
            )
        ],
    )
    fields = ("source_id", "location", "doc_id", "document_revision", "position_id", "source_path")
    meta = {field: record[field] for field in fields}
    later = text[text.index("第20条") :]
    assert sources.coverage([dict(text=prefix + later, metadata=meta)]) == {"e1"}
    assert sources.coverage([dict(text=text[: len(prefix) + 40], metadata=meta)]) == set()
    with pytest.raises(ValueError):
        sources.coverage([dict(text="表名：别的表\n" + later, metadata=meta)])


def test_a_block_printed_twice_on_a_page_covers_both_copies():
    block = "自编组织图：甲公司 30%；乙公司 70%"
    text = "页眉\n" + block + "\n正文说明\n" + block + "\n页脚"
    location = "第 1 页"
    snap = snapshot()
    snap["documents"][0]["records"] = [
        dict(id="r00001", text=text, location=location, page=1, text_sha256=prep.text_sha(text))
    ]
    record = dict(library()[0], location=location, text=text)
    quote = "乙公司 70%"
    second = text.rindex(quote)
    sources = business.BusinessSources(
        business.RecordMap(snap, [record]),
        [
            dict(
                id="e1",
                document_id="doc1",
                record_id="r00001",
                quote=quote,
                quote_sha256=prep.text_sha(quote),
                start=second,
                end=second + len(quote),
            )
        ],
    )
    fields = ("source_id", "location", "doc_id", "document_revision", "position_id", "source_path")
    meta = {field: record[field] for field in fields}
    assert sources.coverage([dict(text=block, metadata=meta)]) == {"e1"}
    with pytest.raises(ValueError):
        sources.coverage([dict(text="不在页面里的文字", metadata=meta)])


def test_frozen_inputs_bind_freeze_record_and_candidate_bytes():
    snap = snapshot()
    data = candidates(snap)
    freeze = dict(
        protocol=business.FREEZE, candidates_file_sha256="a" * 64, snapshot_sha256=digest(snap)
    )
    assert business.frozen_inputs(data, snap, freeze, "a" * 64)["snapshot_sha256"] == digest(snap)
    with pytest.raises(ValueError):
        business.frozen_inputs(data, snap, freeze, "b" * 64)
    with pytest.raises(ValueError):
        business.frozen_inputs(data, snap, dict(freeze, protocol="other"), "a" * 64)


def test_selection_keeps_frozen_order_and_hides_labels():
    data = candidates(snapshot())
    chosen = business.selected(data, "regression", ["c3", "c1"])
    assert [(i, c["id"]) for i, c in chosen] == [(0, "c1"), (2, "c3")]
    assert set(chosen[0][1]["turns"][0]) == {"id", "question"}
    for subset in (["c9"], ["c1", "c1"], []):
        with pytest.raises(ValueError):
            business.selected(data, "regression", subset)
    with pytest.raises(ValueError):
        business.selected(data, "holdout")


def support(verdict):
    content = json.dumps({"verdict": verdict})
    return {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}


def raw_run(data, snap):
    page = library()[2]
    meta = {k: page[k] for k in ("source_id", "location", "doc_id", "document_revision")}
    meta |= {k: page[k] for k in ("position_id", "source_path")}
    first = dict(
        request_id="q1",
        question=data["cases"][0]["turns"][0]["question"],
        state="completed",
        corpus_id="corpus_1",
        retrieval=dict(index="fp"),
        sent_catalog=[dict(id="E1.S1", text=BODY, metadata=meta)],
        support_check=dict(
            version=VERSION,
            checks=[
                dict(state="completed", response=support("direct")),
                dict(state="skipped", reason="budget"),
            ],
        ),
    )
    absent = dict(
        request_id="q2",
        question=data["cases"][1]["turns"][0]["question"],
        state="completed",
        corpus_id="corpus_1",
        retrieval=dict(index="fp"),
        sent_catalog=[],
        answer=dict(status="insufficient", claims=[], missing_info=["资料未写费用"]),
    )

    def row(identifier, request, state, run, result=None):
        value = dict(
            case_id=identifier,
            turn_id="t1",
            strategy="fixed",
            key=f"{identifier}/t1/fixed",
            state=state,
            request_id=request,
            run=run,
            run_sha256=digest(run),
            wall_ms=10.0,
            requires_restart=False,
            calls=[],
            calls_complete=True,
            retrieval_observation=None,
        )
        if result is not None:
            value["result"] = result
        return value

    claims = [dict(kind="fact"), dict(kind="inference")]
    return dict(
        protocol=business.EXECUTION,
        synthetic_only=False,
        inputs=dict(snapshot_sha256=digest(snap)),
        split="regression",
        strategies=["fixed"],
        selected_case_ids=["c1", "c2", "c3"],
        library=dict(corpus_id="corpus_1"),
        identity=dict(embedding_fingerprint="fp", support_check=True),
        source_records=business.RecordMap(snap, library()).manifest(),
        cases=[
            row("c1", "q1", "completed", first, dict(status="supported", claims=claims)),
            row("c2", "q2", "completed", absent, dict(status="insufficient", claims=[])),
            row("c3", "q3", "failed", None),
        ],
        execution="completed",
        frozen_identity_check="passed",
        owner_cleanup="stopped",
        cleanup=dict(model="stopped", worker="stopped", tasks="stopped", library="stopped"),
    )


def test_absent_answers_and_failures_stay_unknown_instead_of_passing():
    snap = snapshot()
    data = candidates(snap)
    result = business.report(raw_run(data, snap), data, snap)
    rows = {row["case_id"]: row for row in result["rows"]}
    assert rows["c1"]["evidence_complete"] is True and rows["c1"]["status_match"] is True
    assert rows["c2"]["evidence_complete"] is None
    assert rows["c2"]["selected_evidence_recall"] is None and rows["c2"]["status_match"] is True
    assert rows["c3"]["completed"] is False and rows["c3"]["status_match"] is None
    # No retrieval observation was recorded, so neither recall definition has a value.
    assert all(rows[c]["point_recall5"] is None and rows[c]["recall5"] is None for c in rows)
    assert result["protocol"] == business.METRICS == "business-metrics-v3"
    # c1 sent one item and it gives the point; c2 has no point, c3 never ran.
    assert [rows[c]["context_precision"] for c in ("c1", "c2", "c3")] == [1.0, None, None]
    block = result["summary"]["fixed"]
    assert block["effectiveness"]["point_recall20"] == dict(value=None, observed=0, expected=3)
    assert block["by_kind"]["single"]["point_recall5"] == dict(value=None, observed=0, expected=3)
    assert block["effectiveness"]["completed"] == dict(value=0.666667, observed=3, expected=3)
    assert block["status"]["overall"] == dict(value=1.0, observed=2, expected=3)
    assert block["effectiveness"]["evidence_complete"] == dict(value=1.0, observed=1, expected=3)
    assert block["effectiveness"]["context_precision"] == dict(value=1.0, observed=1, expected=3)
    assert block["support"] == dict(
        checked_turns=1, direct=1, inference=0, unsupported=0, unknown=1
    )
    assert block["claims"] == dict(observed_turns=2, returned=2, inference=1)
    assert result["execution_complete"] is True and result["semantic_review"] == "pending"


def test_point_recall_takes_the_page_for_a_point_that_also_lists_its_table_row():
    row_text = "借用｜仅校准有效"
    row_location = "第 3 页，表 1，R1C1:R1C2"
    snap = snapshot()
    snap["documents"][0]["records"].append(
        dict(
            id="r00004",
            text=row_text,
            location=row_location,
            page=3,
            text_sha256=prep.text_sha(row_text),
        )
    )
    pages = library()
    pages.append(dict(pages[2], location=row_location, position_id="p4", text=row_text))
    data = candidates(snap)
    data["evidence"].append(
        dict(
            id="e2",
            document_id="doc1",
            record_id="r00004",
            quote=row_text,
            quote_sha256=prep.text_sha(row_text),
            start=0,
            end=len(row_text),
        )
    )
    turn = data["cases"][0]["turns"][0]
    turn["required_points"] = deepcopy(turn["required_points"])  # c1 and c3 share the point
    turn["required_points"][0]["support_alternatives"] = [["e1"], ["e2"]]
    turn["sufficient_evidence_sets"] = [["e1"], ["e2"]]
    sources = business.BusinessSources(business.RecordMap(snap, pages), data["evidence"])
    fields = ("source_id", "location", "doc_id", "document_revision", "position_id", "source_path")
    page_row = dict(text=BODY, metadata={k: pages[2][k] for k in fields})
    view = business.turn_view(turn)
    # Unit-level: the table-row twin of the same page counts as a miss and halves the recall.
    assert sources.rank([page_row], view["relevant_evidence_ids"], 5)["recall"] == 0.5
    # Point-level: the page alone satisfies the point.
    assert point_rank(sources, [page_row], point_alternatives(view), 5) == dict(
        recall=1.0, mrr=1.0, hits=[0], first_rank=1
    )
    gap = data["cases"][1]["turns"][0]
    assert point_alternatives(business.turn_view(gap)) == []


def test_context_precision_counts_sent_items_that_give_part_of_a_point():
    snap = snapshot()
    data = candidates(snap)
    pages = library()
    sources = business.BusinessSources(business.RecordMap(snap, pages), data["evidence"])
    fields = ("source_id", "location", "doc_id", "document_revision", "position_id", "source_path")

    def item(identifier, page):
        return dict(id=identifier, text=page["text"], metadata={k: page[k] for k in fields})

    points = point_alternatives(business.turn_view(data["cases"][0]["turns"][0]))
    gold, other = item("E1.S1", pages[2]), item("E2.S1", pages[0])
    assert context_precision(sources, [gold, other], points) == 0.5
    assert context_precision(sources, [other], points) == 0.0
    # The segments of one evidence entry are one item.
    assert context_precision(sources, [gold, dict(other, id="E1.S2")], points) == 1.0


@pytest.mark.parametrize("change", ["question", "digest", "order"])
def test_tampered_or_reordered_rows_are_rejected(change):
    snap = snapshot()
    data = candidates(snap)
    raw = raw_run(data, snap)
    if change == "question":
        raw["cases"][0]["run"]["question"] = "改写的问题"
        raw["cases"][0]["run_sha256"] = digest(raw["cases"][0]["run"])
    elif change == "digest":
        raw["cases"][1]["run"]["corpus_id"] = "corpus_2"
    else:
        raw["cases"].reverse()
    with pytest.raises(ValueError):
        business.report(raw, data, snap)


def test_support_calls_are_counted_as_qa_cost():
    call = dict(
        phase="claim_support_v1",
        attempted=True,
        returned=True,
        schema_valid=None,
        usage=dict(status="reported", input_tokens=30, output_tokens=4),
    )
    assert cost([call])["input_tokens"] == 30


def test_worktree_points_to_main_checkout(tmp_path):
    main = tmp_path / "main"
    (main / ".git" / "worktrees" / "side").mkdir(parents=True)
    side = tmp_path / "side"
    side.mkdir()
    (side / ".git").write_text(
        f"gitdir: {main / '.git' / 'worktrees' / 'side'}\n", encoding="utf-8"
    )
    assert business.main_checkout(side) == main.resolve()
    assert business.main_checkout(main) == main.resolve()
    with pytest.raises(ValueError):
        business.main_checkout(tmp_path)


def test_raw_report_without_manifest_text_is_not_rewritten():
    snap = snapshot()
    data = candidates(snap)
    raw = raw_run(data, snap)
    before = deepcopy(raw)
    business.report(raw, data, snap)
    assert raw == before


def test_a_partial_supported_answer_does_not_match_a_supported_turn():
    # #64: only runs that carry the mark change; c2 (insufficient) and older runs do not.
    snap = snapshot()
    data = candidates(snap)
    raw = raw_run(data, snap)
    raw["cases"][0]["result"] = dict(raw["cases"][0]["result"], partial=True)
    rows = {row["case_id"]: row for row in business.report(raw, data, snap)["rows"]}
    assert rows["c1"]["status"] == "supported" and rows["c1"]["status_match"] is False
    assert rows["c2"]["status_match"] is True
