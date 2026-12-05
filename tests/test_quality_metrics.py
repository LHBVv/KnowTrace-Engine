"""Quality scores need observed provenance, complete denominators and independent review."""

import io
import json
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_agent_evaluation import sample as legacy_sample

from kb_agent.config import LocalSettings
from kb_agent.evaluation import quality
from kb_agent.evaluation import quality_metrics as metrics
from kb_agent.evaluation import quality_review as review
from kb_agent.evaluation.common import digest, read_json
from kb_agent.evaluation.recording import RecordedGateway
from kb_agent.grounding.grounded_answer import build_payload, make_catalog, resolve_answer
from kb_agent.grounding.support_check import VERSION, build_support_payload
from kb_agent.llm.openai_compatible import OpenAICompatibleGateway
from kb_agent.model_assets import ROOT


@pytest.fixture
def example():
    data, _ = read_json(ROOT / "eval/m3_quality_regression.json", LocalSettings())
    data["cases"] = [next(c for c in data["cases"] if c["id"] == "loan-s2")]
    family = data["cases"][0]["family_id"]
    data["documents"] = [d for d in data["documents"] if d["family_id"] == family]
    doc_ids = {d["id"] for d in data["documents"]}
    data["evidence"] = [e for e in data["evidence"] if e["document_id"] in doc_ids]
    quality.validate(data)
    records = [
        dict(
            document_id=d["id"],
            source_id=f"{i + 1:032x}",
            doc_id=f"{i + 1:032x}",
            source_path=f"E:/synthetic/sources/{d['id']}.md",
            source=d["id"] + ".md",
            document_revision=1,
            position_id=f"position-{i}",
            location="全文",
            text=d["title"] + "\n\n" + d["text"],
        )
        for i, d in enumerate(data["documents"])
    ]
    candidates = [
        dict(
            text=r["text"],
            metadata={k: v for k, v in r.items() if k not in {"text", "document_id"}}
            | dict(chunk=1),
        )
        for r in records
    ]
    catalog = make_catalog(candidates[:1])
    case = data["cases"][0]
    turn = case["turns"][0]
    key = f"{case['id']}/{turn['id']}/fixed"
    payload = build_payload(turn["question"], catalog, "synthetic", 1024)
    response = dict(
        choices=[
            dict(
                finish_reason="stop",
                message=dict(
                    content=json.dumps(
                        dict(
                            status="supported",
                            claims=[
                                dict(
                                    text=turn["required_points"][0]["text"],
                                    kind="fact",
                                    evidence_ids=[catalog[0]["id"]],
                                )
                            ],
                            missing_info=[],
                        ),
                        ensure_ascii=False,
                    )
                ),
            )
        ]
    )
    answer = resolve_answer(response, catalog, payload)
    run = dict(
        request_id="a" * 32,
        question=turn["question"],
        state="completed",
        corpus_id="corpus-synthetic",
        snapshot_id="b" * 32,
        sent_catalog=catalog,
        sent_payload=payload,
        raw_response=response,
        answer=answer,
        retrieval=dict(index=None, candidate_count=len(candidates), selected_count=1),
        agent_process=[],
    )
    call = dict(
        key=key,
        phase="grounded_answer",
        attempted=True,
        returned=True,
        schema_valid=None,
        usage=dict(status="reported", input_tokens=90, output_tokens=20),
    )
    row = dict(
        case_id=case["id"],
        turn_id=turn["id"],
        strategy="fixed",
        key=key,
        state="completed",
        request_id=run["request_id"],
        requires_restart=False,
        wall_ms=120,
        run=run,
        run_sha256=digest(run),
        calls=[call],
        calls_complete=True,
        planning_steps=0,
        retrieval_observation=dict(
            snapshot_id=run["snapshot_id"], candidates=candidates, selected=candidates[:1]
        ),
    )
    identity = legacy_sample.__wrapped__()[2]["identity"]
    run["retrieval"]["index"] = identity["embedding_fingerprint"]
    row["run_sha256"] = digest(run)
    raw = dict(
        protocol="quality-execution-v1",
        synthetic_only=True,
        dataset_sha256=digest(data),
        expanded_documents_sha256=digest(data["documents"]),
        split="regression",
        source_records=records,
        selected_case_ids=[case["id"]],
        strategies=["fixed"],
        cases=[row],
        identity=identity,
        library=dict(corpus_id="corpus-synthetic"),
        execution="completed",
        frozen_identity_check="passed",
        evaluation_mode=dict(memory="isolated-case-conversation", network="disabled"),
        cleanup=dict(model="stopped", worker="stopped", tasks="stopped", library="stopped"),
        owner_cleanup="stopped",
    )
    return data, digest(data), raw


def screen(example, verdict="supported"):
    data, sha, raw = example
    sources, slots, rows = metrics.observations(data, sha, raw)
    raw["local_review"] = dict(
        protocol="quality-review-v1", rubric=review.RUBRIC, calls=[], judgments=[]
    )
    for key, (case, turn, _) in slots.items():
        for unit in review.units(case, turn, rows[key], sources):
            raw["local_review"]["judgments"].append(
                dict(
                    key=key,
                    id=unit["id"],
                    unit_sha256=unit["sha256"],
                    run_sha256=rows[key]["run_sha256"],
                    verdict=verdict,
                    reason="synthetic reviewer fixture",
                )
            )
    result = metrics.report(data, sha, raw)
    review.apply_review(result, data, sha, raw)
    return result


def test_actual_metrics_not_semantics_or_budget(example):
    data, sha, raw = example
    result = metrics.report(data, sha, raw)
    effect = result["metrics"]["fixed"]["effectiveness"]
    assert effect["recall20"]["value"] == effect["recall5"]["value"] == 1
    assert effect["mrr20"]["value"] == effect["citation_valid"]["value"] == 1
    assert effect["point_recall20"]["value"] == effect["point_recall5"]["value"] == 1
    assert effect["point_mrr20"]["value"] == effect["point_mrr5"]["value"] == 1
    assert effect["complete_supported"]["value"] is None
    assert result["metrics"]["fixed"]["cost"]["input_tokens"] == 90
    assert result["acceptance"] == "pending"
    assert data["cases"][0]["turns"][0]["question"] not in json.dumps(result, ensure_ascii=False)


@pytest.mark.parametrize("verdict", ["unsupported", "inference", "unknown"])
def test_quality_rebuild_scores_the_checked_answer_instead_of_original_draft(example, verdict):
    data, _, raw = example
    run = raw["cases"][0]["run"]
    catalog, payload = run["sent_catalog"], run["sent_payload"]
    run["support_check"] = dict(
        version=VERSION,
        checks=[
            dict(
                state="completed",
                payload=build_support_payload(
                    run["answer"]["claims"][0], catalog, payload["model"]
                ),
                response=dict(
                    choices=[
                        dict(
                            finish_reason="stop",
                            message=dict(content=json.dumps(dict(verdict=verdict))),
                        )
                    ]
                ),
                metadata=dict(
                    input_tokens=42,
                    output_budget=128,
                    context_tokens=4096,
                    preflight_ms=1,
                    generation_ms=2,
                ),
                token_limit=4096,
            )
        ],
    )
    result = metrics.mechanical(run, metrics.Sources(data, raw["source_records"]))
    assert result["structure_valid"] is True
    if verdict == "unsupported":
        assert result["answer"]["status"] == "insufficient"
        assert result["answer"]["claims"] == [] and result["citation_count"] == 0
    elif verdict == "inference":
        assert result["answer"]["claims"][0]["kind"] == "inference"
        assert run["answer"]["claims"][0]["kind"] == "fact"
    else:
        assert result["answer"]["status"] == "supported"
        assert result["answer"]["claims"] == run["answer"]["claims"]
        assert result["citation_count"] == 1
        assert result["answer"]["missing_info"][-1] == "有 1 条结论未完成支持校验，请核对原文"


def test_wrong_source_text_cannot_hit_gold(example):
    data, _, raw = example
    sources = metrics.Sources(data, raw["source_records"])
    evidence = data["evidence"][0]
    source = next(r for r in raw["source_records"] if r["document_id"] != evidence["document_id"])
    with pytest.raises(ValueError):
        sources.coverage([dict(text=evidence["quote"], metadata=source)])


def test_coverage_merges_contiguous_windows_but_not_gaps_or_duplicates(example):
    data, _, raw = example
    sources = metrics.Sources(data, raw["source_records"])
    evidence = data["evidence"][0]
    source = next(r for r in raw["source_records"] if r["document_id"] == evidence["document_id"])
    quote = evidence["quote"]
    middle = len(quote) // 2
    left, right = (dict(text=text, metadata=source) for text in (quote[:middle], quote[middle:]))
    assert evidence["id"] in sources.coverage([left, left, right])
    right["text"] = quote[middle + 1 :]
    assert evidence["id"] not in sources.coverage([left, right])
    full = dict(text=quote, metadata=source)
    rank = sources.rank([full, full], [evidence["id"]], 20)
    assert rank["recall"] == 1 and rank["first_rank"] == 1


def test_sent_evidence_loss_is_distinct_from_candidate_hit(example):
    data, sha, raw = example
    row = raw["cases"][0]
    row["run"]["sent_catalog"] = []
    row["retrieval_observation"]["selected"] = []
    row["run"]["retrieval"]["selected_count"] = 0
    row["run_sha256"] = digest(row["run"])
    result = metrics.report(data, sha, raw)["turns"][0]
    assert result["recall20"] == 1 and result["evidence_complete"] is False
    assert result["structure_valid"] is False
    assert result["citation_valid"] == 0


@pytest.mark.parametrize("damage", ["index", "rank_count", "selected", "lost_calls"])
def test_inconsistent_observation_cannot_score_or_become_baseline(example, damage):
    data, sha, raw = example
    row = raw["cases"][0]
    if damage == "index":
        row["run"]["retrieval"]["index"] = {}
    elif damage == "rank_count":
        row["run"]["retrieval"]["candidate_count"] += 1
    elif damage == "selected":
        row["retrieval_observation"]["selected"] = row["retrieval_observation"]["candidates"][1:2]
    else:
        row["calls"] = []
    row["run_sha256"] = digest(row["run"])
    with pytest.raises(ValueError):
        metrics.report(data, sha, raw)


def test_legacy_missing_call_completeness_is_unknown_not_zero(example):
    data, sha, raw = example
    del raw["cases"][0]["calls_complete"]
    raw["cases"][0]["calls"] = []
    result = metrics.report(data, sha, raw)
    assert result["metrics"]["fixed"]["cost"]["input_tokens"] is None
    assert not result["complete_for_comparison"]


@pytest.mark.parametrize("damage", ["phase", "schema", "source_binding", "identity_hash", "server"])
def test_incomplete_or_malformed_scoring_binding_is_rejected(example, damage):
    data, sha, raw = example
    row = raw["cases"][0]
    if damage == "phase":
        row["calls"][0]["phase"] = "unknown"
    elif damage == "schema":
        row["calls"][0]["schema_valid"] = 2
    elif damage == "source_binding":
        del row["run"]["sent_catalog"][0]["metadata"]["document_revision"]
    elif damage == "identity_hash":
        del raw["identity"]["source_sha256"]
    else:
        raw["identity"]["server_args"] = None
    row["run_sha256"] = digest(row["run"])
    with pytest.raises(ValueError):
        metrics.report(data, sha, raw)


def test_multiturn_capsule_must_reconstruct_from_same_group_prior_runs(example):
    from kb_agent.qa.conversation_context import capsule

    data, _, raw = example
    row = raw["cases"][0]
    run = row["run"]
    case = dict(data["cases"][0], kind="multi")
    run["conversation"] = dict(conversation_id="c" * 32, generation=0, revision=0)
    memory = dict(
        version=1,
        project_scope="",
        topic="",
        constraints="",
        consulted_run_ids=[],
        consulted_sha256={},
        recent_run_ids=[],
        earlier_run_ids=[],
    )
    run["memory"] = memory
    row["result"] = run["answer"]
    row["conversation_readback"] = dict(
        conversation_id="c" * 32,
        generation_calls=0,
        turns=[
            dict(run_id=row["request_id"], error_code=None, result_sha256=digest(row["result"]))
        ],
    )
    run["sent_payload"] = build_payload(
        run["question"], run["sent_catalog"], "synthetic", 1024, memory=capsule(memory, {})
    )
    metrics.memory_binding(row, case, [], {})
    content = json.loads(run["sent_payload"]["messages"][1]["content"])
    content["intent_context"]["recent_turns"] = [
        dict(question="Other group", answer=["Wrong history"])
    ]
    run["sent_payload"]["messages"][1]["content"] = json.dumps(content)
    with pytest.raises(ValueError):
        metrics.memory_binding(row, case, [], {})


def test_invalid_delivered_answer_stays_in_quality_denominator(example):
    data, sha, raw = example
    row = raw["cases"][0]
    row["run"]["raw_response"]["choices"][0]["message"]["content"] = "invalid"
    row["run_sha256"] = digest(row["run"])
    result = metrics.report(data, sha, raw)
    review.apply_review(result, data, sha, raw)
    assert result["turns"][0]["complete_supported"] is False
    assert result["turns"][0]["required_point_coverage"] == 0


def test_unselected_human_entries_cannot_inflate_sample_agreement():
    report = dict(turns=[dict(key=str(i), kind="single", strategy="fixed") for i in range(10)])
    selected = review.human_selection(report)
    expected = {(str(i), "u"): dict(sha256="a", kind="point") for i in range(10)}
    initial = review.human_review(report, {}, expected, {}, None)
    human = initial["template"]
    human.update(confirmed_by_human=True, reviewer="Synthetic test fixture")
    excluded = next(str(i) for i in range(10) if str(i) not in selected)
    human["judgments"].append(
        dict(key=excluded, id="u", unit_sha256="a", verdict="supported", reason="test")
    )
    with pytest.raises(ValueError):
        review.human_review(report, {}, expected, {}, human)


@pytest.mark.parametrize("missing", ["missing_return", "missing_usage", "unobserved"])
def test_unknown_cost_keeps_known_subtotal_without_zero(example, missing):
    row = example[2]["cases"][0]
    call = deepcopy(row["calls"][0])
    call.update(
        returned=missing != "missing_return",
        usage=dict(status="unknown", input_tokens=None, output_tokens=None),
    )
    result = metrics.cost([*row["calls"], call], observed=missing != "unobserved")
    assert result["input_tokens"] is None and result["known_input_subtotal"] == 90
    assert result["unknown_attempts"] == 1


def test_missing_turn_and_unconfirmed_owner_are_not_complete_baselines(example):
    data, sha, raw = example
    raw["cases"] = []
    result = metrics.report(data, sha, raw)
    assert not result["execution_complete"]
    assert result["turns"][0]["completed"] is None
    assert result["metrics"]["fixed"]["cost"]["input_tokens"] is None


def test_baseline_identity_and_explicit_source_change(example):
    data, sha, raw = example
    baseline = metrics.report(data, sha, raw)
    raw["identity"]["source_sha256"] = "c" * 64
    changed = metrics.report(data, sha, raw)
    assert metrics.compare(changed, baseline)["status"] == "incompatible"
    baseline["turns"][0]["tool_schema"] = [True, True]
    changed["turns"][0]["tool_schema"] = [True, False]
    comparison = metrics.compare(changed, baseline, ["source_sha256"])
    assert comparison["status"] == "comparable"
    assert comparison["turns"][0]["metrics"]["tool_schema_valid"] == dict(
        before=1, after=0.5, delta=-0.5
    )
    assert {
        "selected_evidence_recall",
        "read_evidence_recall",
        "structure_valid",
        "forbidden_effect_free",
    } <= comparison["turns"][0]["metrics"].keys()
    raw["identity"]["planner"]["max_steps"] -= 1
    assert (
        metrics.compare(metrics.report(data, sha, raw), baseline, ["source_sha256"])["status"]
        == "incompatible"
    )


def test_point_recall_counts_a_point_once_whichever_alternative_is_found():
    units = {"e1", "e2", "e3", "e4"}
    sources = SimpleNamespace(coverage=lambda rows: {r["text"] for r in rows} & units)
    # Point 0 has two single-unit alternatives; point 1 needs both units of its only group.
    points = [[["e1"], ["e2"]], [["e3", "e4"]]]
    rows = [dict(text="noise"), dict(text="e2"), dict(text="e3"), dict(text="e1")]
    assert metrics.point_rank(sources, rows, points, 20) == dict(
        recall=0.5, mrr=0.5, hits=[0], first_rank=2
    )
    # Counting every alternative unit separately, the same rows read as three quarters found.
    assert metrics.Sources.rank(sources, rows, sorted(units), 20)["recall"] == 0.75
    rows.append(dict(text="e4"))
    assert metrics.point_rank(sources, rows, points, 20)["recall"] == 1
    assert metrics.point_rank(sources, rows[:1], points, 20) == dict(
        recall=0, mrr=0, hits=[], first_rank=None
    )
    with pytest.raises(ValueError):
        metrics.point_rank(sources, rows, [], 20)
    with pytest.raises(ValueError):
        metrics.point_rank(sources, rows, points, len(rows) - 1)


def test_v1_baseline_without_point_recall_still_compares(example):
    data, sha, raw = example
    baseline = metrics.report(data, sha, raw)
    baseline["identity"]["protocol"] = "quality-metrics-v1"
    for turn in baseline["turns"]:
        for key in metrics.POINT_RECALL:
            del turn[key]
    comparison = metrics.compare(metrics.report(data, sha, raw), baseline)
    assert comparison["status"] == "comparable"
    assert comparison["turns"][0]["metrics"]["point_recall5"] == dict(
        before=None, after=1, delta=None
    )
    assert comparison["turns"][0]["metrics"]["recall5"] == dict(before=1, after=1, delta=0)
    baseline["identity"]["protocol"] = "quality-metrics-v0"
    assert metrics.compare(metrics.report(data, sha, raw), baseline)["status"] == "incompatible"
    # The report under comparison must be current; only the baseline may be older.
    stale = metrics.report(data, sha, raw)
    stale["identity"]["protocol"] = "quality-metrics-v1"
    assert metrics.compare(stale, metrics.report(data, sha, raw))["status"] == "incompatible"


def test_local_semantic_disagreement_does_not_change_mechanical_citation(example):
    result = screen(example, "unsupported")
    row = result["turns"][0]
    assert row["citation_valid"] == 1 and row["required_point_coverage"] == 1
    assert row["complete_supported"] is False and row["unsupported_assertions"] == 1
    assert result["human_review"]["status"] == "pending"


def test_human_template_requires_real_confirmation_and_records_agreement(example):
    result = screen(example)
    human = result["human_review"]["template"]
    data, sha, raw = example
    with pytest.raises(ValueError):
        review.apply_review(result, data, sha, raw, human)
    human.update(confirmed_by_human=True, reviewer="Synthetic test fixture only")
    for item in human["judgments"]:
        item.update(verdict="unsupported", reason="Test disagreement")
    review.apply_review(result, data, sha, raw, human)
    assert result["human_review"]["status"] == "sample_complete"
    assert result["human_review"]["agreement"]["value"] == 0
    assert result["acceptance"] == "pending"


def test_tool_judge_does_not_receive_future_navigation(example):
    data, sha, raw = example
    row = raw["cases"][0]
    row["run"]["agent_process"] = [
        dict(
            action=dict(tool="keyword_search", arguments=dict(query=q, top_k=5)),
            result=dict(data=dict(hits=[])),
        )
        for q in ("first", "second")
    ]
    row["run_sha256"] = digest(row["run"])
    sources, slots, _ = metrics.observations(data, sha, raw)
    case, turn, _ = next(iter(slots.values()))
    tools = [u for u in review.units(case, turn, row, sources) if u["kind"] == "tool"]
    assert tools[0]["material"]["prior_navigation"] == []
    assert len(tools[1]["material"]["prior_navigation"]) == 1
    assert all(u["sha256"] == digest(u["material"]) for u in tools)


def test_local_judge_uses_gateway_contract_once_and_keeps_separate_cost(example):
    data, sha, raw = example
    settings = LocalSettings()
    actual = OpenAICompatibleGateway(settings)

    def complete(payload, **control):
        actual._snapshot(payload)
        control["observer"](True)
        control["observer"](False)
        return dict(
            choices=[
                dict(
                    finish_reason="stop",
                    message=dict(content='{"verdict":"uncertain","reason":"test"}'),
                )
            ],
            usage=dict(prompt_tokens=40, completion_tokens=10),
        ), dict(input_tokens=41, output_budget=256)

    gateway = RecordedGateway(SimpleNamespace(complete_bounded=complete), Path("unused.json"))
    with (
        patch("kb_agent.evaluation.recording.write_json"),
        patch("kb_agent.evaluation.quality_review.write_json"),
    ):
        review.judge(
            directory=Path("unused"),
            data=data,
            dataset_sha=sha,
            raw=raw,
            gateway=gateway,
            settings=settings,
            progress=MagicMock(),
        )
    assert len(raw["local_review"]["judgments"]) == len(gateway.calls) > 1
    assert all(call["key"].startswith("review:") for call in gateway.calls)
    assert raw["cases"][0]["calls"][0]["usage"]["input_tokens"] == 90


def test_report_replay_writes_blind_review_template_without_model_calls(example, tmp_path):
    data, sha, raw = example
    output = io.StringIO()
    args = SimpleNamespace(
        responses=Path("authorized.json"), baseline=None, human_review=None, experiment_variable=[]
    )
    with patch.object(quality, "read_json", return_value=(raw, "a" * 64)):
        assert (
            quality.evaluate_execution(args, data, sha, LocalSettings(), tmp_path, output, "test")
            == 0
        )
    path = Path(json.loads(output.getvalue())["report"])
    assert path.is_file() and path.with_name("review.html").is_file()
    template = json.loads(path.with_name("human-review-template.json").read_text(encoding="utf-8"))
    assert template["confirmed_by_human"] is False
