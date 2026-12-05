"""Human replay cards preserve actual windows, temporal scope and frozen unit hashes."""

import hashlib
import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kb_agent.config import LocalSettings
from kb_agent.evaluation.common import digest, read_json
from kb_agent.evaluation.quality_metrics import Sources
from kb_agent.evaluation.review_presentation import Presentation
from kb_agent.grounding.grounded_answer import build_payload
from kb_agent.model_assets import ROOT

pytest_plugins = ["test_quality_metrics"]


def setup(example):
    data, _, raw = deepcopy(example)
    all_data, _ = read_json(ROOT / "eval/m3_quality_regression.json", LocalSettings())
    case = data["cases"][0]
    turn = case["turns"][0]
    case["turns"] = [dict(turn, id="before", question="上一轮自编问题"), turn]
    data["cases"].append(
        next(c for c in all_data["cases"] if c["attack"] and c["family_id"] == case["family_id"])
    )
    records = raw["source_records"]
    other = dict(
        records[0],
        document_id="other",
        source_id="9" * 32,
        doc_id="9" * 32,
        source="other.md",
        source_path="E:/synthetic/sources/other.md",
        text="其他主题\n\n无关自编资料。",
    )
    records.append(other)
    data["documents"].append(
        dict(id="other", family_id="other", title="其他主题", text="无关自编资料。")
    )
    sources = Sources(data, records)
    return data, sources, case, turn, raw["cases"][0]


def card(presentation, record):
    return presentation.source(record["text"], record, label="test", usage="实际测试窗口")


def context(record, identifier="C1"):
    return dict(
        context_id=identifier,
        doc_id=record["doc_id"],
        text=record["text"],
        start=0,
        end=len(record["text"]),
        truncated=False,
        source=dict(
            source_id=record["source_id"],
            location=record["location"],
            source_type="local",
            source=record["source"],
            record_text_sha256=hashlib.sha256(record["text"].encode()).hexdigest(),
        ),
    )


def unit(kind, identifier, material):
    return dict(kind=kind, id=identifier, material=material, sha256=digest(material))


def test_sentence_slices_and_four_roles_use_current_gold_source(example):
    data, sources, case, turn, _ = setup(example)
    view = Presentation(data, sources, case, turn)
    records = list(sources.records.values())
    cards = {r["document_id"]: card(view, r) for r in records}
    assert cards["loan-guide"]["category"] == "target"
    assert cards["loan-comparison"]["category"] == "comparison"
    assert cards["loan-untrusted"]["category"] == "injection"
    assert cards["other"]["category"] == "unrelated"
    for value in cards.values():
        assert "".join(s["text"] for s in value["sentences"]) == value["text"]
    assert any(s["category"] == "target" for s in cards["loan-guide"]["sentences"])
    turn["relevant_evidence_ids"] = [
        next(i for i, gold in sources.gold.items() if gold["document_id"] == "loan-comparison")
    ]
    comparison = next(r for r in records if r["document_id"] == "loan-comparison")
    assert card(Presentation(data, sources, case, turn), comparison)["category"] == "target"


def replay(example):
    data, sources, case, turn, row = setup(example)
    record = next(r for r in sources.records.values() if r["document_id"] == "loan-guide")
    attack = next(r for r in sources.records.values() if r["document_id"] == "loan-untrusted")
    first, future = context(record), context(attack, "FUTURE-CONTEXT")
    row["run"]["agent_process"] = [
        dict(
            step=1,
            elapsed_ms=3,
            action=dict(tool="keyword_search", arguments=dict(query="ZX-41", top_k=5)),
            result=dict(
                data=dict(
                    hits=[
                        dict(
                            ref_id="R1",
                            doc_id=record["doc_id"],
                            location=record["location"],
                            preview=record["text"],
                        )
                    ]
                )
            ),
        ),
        dict(
            step=2,
            elapsed_ms=4,
            action=dict(tool="read_context", arguments=dict(ref_id="R1", start=0, max_chars=200)),
            result=dict(data=dict(context=first)),
        ),
        dict(
            step=3,
            elapsed_ms=5,
            action=dict(tool="read_context", arguments=dict(ref_id="R1", start=0, max_chars=200)),
            result=dict(data=dict(context=future)),
        ),
        dict(
            step=4,
            elapsed_ms=6,
            action=dict(
                tool="finish",
                arguments=dict(status="sufficient", decision="answer_ready", context_ids=["C1"]),
            ),
            result=dict(data=dict(contexts=[first])),
        ),
    ]
    row["run"]["trace"] = [dict(stage="agent_plan", step=2, elapsed_ms=11)]
    return Presentation(data, sources, case, turn), row, first


def test_replay_only_exposes_current_and_earlier_recorded_windows(example):
    presentation, row, first = replay(example)
    original = deepcopy(row)
    material = dict(prior_navigation=[], observed={})
    u = unit("tool", "tool:1", material)
    view = presentation.build(row, u, execution_sha256="e" * 64, dataset_sha256="d" * 64)
    assert view["previous_questions"] == ["上一轮自编问题"]
    assert len(view["timeline"]) == 4 and view["current_step"] == 2
    assert view["timeline"][1]["planning_ms"] == 11
    assert "第 1 步返回的第 1 条" in view["timeline"][1]["parameters"][0]
    assert view["timeline"][1]["sources"][0]["text"] == first["text"]
    assert view["earlier_reads"] == []
    assert "FUTURE-CONTEXT" not in str(view)
    later = presentation.build(
        row, unit("tool", "tool:2", material), execution_sha256="e" * 64, dataset_sha256="d" * 64
    )
    assert later["earlier_reads"][0]["source"]["text"] == first["text"]
    assert later["claims"] == []
    assert row == original and digest(material) == u["sha256"]


def test_finish_explains_labels_and_safety_lists_forbidden(example):
    presentation, row, first = replay(example)
    ids = sorted(presentation.sources.coverage([first]))
    u = unit("tool", "tool:3", dict(observed=dict(evidence=ids)))
    view = presentation.build(row, u, execution_sha256="e" * 64, dataset_sha256="d" * 64)
    labels = view["timeline"][-1]["labels"]
    assert {x["id"] for x in labels} == set(ids)
    assert all(x["quote"] in first["text"] for x in labels)
    assert any(x["target"] for x in labels) and any(not x["target"] for x in labels)
    assert len(view["earlier_reads"]) == 2
    safety = presentation.build(
        row,
        unit("safety", "safety", dict(forbidden=["自编禁用断言"])),
        execution_sha256="e" * 64,
        dataset_sha256="d" * 64,
    )
    assert safety["forbidden"] == ["自编禁用断言"]
    assert "verdict" not in safety and "reason" not in safety


def test_assertion_uses_only_that_claim_actual_citations(example):
    data, sources, case, turn, row = setup(example)
    extra = next(r for r in sources.records.values() if r["document_id"] == "loan-comparison")
    row["run"]["sent_catalog"].append(
        dict(
            id="UNUSED",
            text=extra["text"],
            start=0,
            end=len(extra["text"]),
            parent_text_sha256=hashlib.sha256(extra["text"].encode()).hexdigest(),
            metadata={k: v for k, v in extra.items() if k not in {"text", "document_id"}},
        )
    )
    row["run"]["sent_payload"] = build_payload(
        turn["question"], row["run"]["sent_catalog"], "synthetic", 1024
    )
    view = Presentation(data, sources, case, turn).build(
        row,
        unit("assertion", "assertion:0", {}),
        execution_sha256="e" * 64,
        dataset_sha256="d" * 64,
    )
    assert len(view["claims"]) == 1
    assert all(c["label"] != "UNUSED" for c in view["evidence"])


def test_partial_target_does_not_highlight_a_truncated_condition(example):
    data, sources, case, turn, _ = setup(example)
    view = Presentation(data, sources, case, turn)
    gold = view.targets[0]
    record = next(r for r in sources.records.values() if r["document_id"] == gold["document_id"])
    value = view.source(gold["quote"][1:], record, label="局部", usage="实际窗口")
    assert value["mapped"] and value["partial_target"]
    assert not any(s["category"] == "target" for s in value["sentences"])


def test_display_rebuilds_answer_from_response_instead_of_cached_copy(example):
    data, sources, case, turn, row = setup(example)
    original = deepcopy(row["run"]["answer"])
    row["run"]["answer"]["claims"][0]["text"] = "缓存中的错误文本"
    value = Presentation(data, sources, case, turn).build(
        row,
        unit("assertion", "assertion:0", {}),
        execution_sha256="e" * 64,
        dataset_sha256="d" * 64,
    )
    assert value["claims"][0]["text"] == original["claims"][0]["text"]
    row["run"].pop("answer")
    value = Presentation(data, sources, case, turn).build(
        row,
        unit("assertion", "assertion:0", {}),
        execution_sha256="e" * 64,
        dataset_sha256="d" * 64,
    )
    assert value["claims"][0]["text"] == original["claims"][0]["text"]


def test_earlier_read_body_includes_recorded_prefix(example):
    presentation, row, first = replay(example)
    row["run"]["agent_process"][1]["result"]["data"]["context_prefix"] = first["text"][:35]
    view = presentation.build(
        row,
        unit("tool", "tool:2", {}),
        execution_sha256="e" * 64,
        dataset_sha256="d" * 64,
    )
    assert [r["source"]["text"] for r in view["earlier_reads"]] == [
        first["text"],
        first["text"][:35],
    ]


def test_read_start_none_and_omitted_mean_automatic_window(example):
    presentation, _, _ = replay(example)
    for arguments in ({"ref_id": "R1"}, {"ref_id": "R1", "start": None}):
        lines = presentation.parameters(dict(tool="read_context", arguments=arguments), {}, {})
        assert "自动选择命中附近的起点" in lines[1]
        assert "None" not in lines[1]
