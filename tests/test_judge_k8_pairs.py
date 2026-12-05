"""Synthetic receipts: frozen question/history binding, zero-call gaps and durable fees."""

import importlib.util
import json
import sys
from copy import deepcopy
from decimal import Decimal
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from test_business_evaluation import candidates, library, snapshot

from kb_agent.config import LocalSettings
from kb_agent.evaluation.business import RecordMap
from kb_agent.evaluation.common import digest
from kb_agent.grounding.grounded_answer import build_payload, make_catalog, resolve_answer

spec = importlib.util.spec_from_file_location("judge_k8_pairs", ROOT / "scripts/judge_k8_pairs.py")
judge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(judge)


@pytest.fixture
def example():
    snap = snapshot()
    snap["source_category"] = "public"  # All contents remain the self-authored test fixture.
    data = candidates(snap)
    multi = data["cases"][2]
    multi["kind"] = "multi"
    second = deepcopy(multi["turns"][0])
    second.update(id="t2", question="那借用前提呢？")
    multi["turns"].append(second)
    records = library()
    mapping = RecordMap(snap, records)
    plan = dict(
        source_category="public",
        cases=[
            dict(
                case_id=c["id"],
                turns=[
                    dict(turn_id=t["id"], question_sha256=judge.sha(t["question"].encode()))
                    for t in c["turns"]
                ],
            )
            for c in data["cases"]
        ],
    )
    plan_sha = "1" * 64
    receipt = dict(
        schema="knowtrace-k8-path-v1",
        path="direct",
        plan_sha256=plan_sha,
        workspace_id="synthetic-workspace",
        knowledge_base_id="synthetic-kb",
        rows=[],
    )
    runs = {}
    for case in data["cases"]:
        earlier = []
        for turn in case["turns"]:
            rid = "request-" + str(len(runs))
            key = judge.run_key(receipt["workspace_id"], rid)
            gap = case["id"] == "c2"
            working = turn["question"]
            if earlier:
                working += judge.QUESTION_LABEL + earlier[0][0]
            binding = dict(
                protocol="engine-grpc-v0",
                request_id=rid,
                workspace_id=receipt["workspace_id"],
                knowledge_base_ids=["synthetic-kb"],
                strategy=1,
                support_check=False,
            )
            if working != turn["question"]:
                binding["question"] = turn["question"]
            catalog = (
                []
                if gap
                else make_catalog(
                    [
                        dict(
                            text=records[2]["text"],
                            metadata={k: v for k, v in records[2].items() if k != "text"},
                        )
                    ]
                )
            )
            payload = None if gap else build_payload(working, catalog, "synthetic", 1024)
            raw = (
                None
                if gap
                else dict(
                    choices=[
                        dict(
                            finish_reason="stop",
                            message=dict(
                                content=json.dumps(
                                    dict(
                                        status="supported",
                                        claims=[
                                            dict(
                                                text="校准有效时可借用。",
                                                kind="fact",
                                                evidence_ids=[catalog[0]["id"]],
                                            )
                                        ],
                                        missing_info=[],
                                    )
                                )
                            ),
                        )
                    ]
                )
            )
            answer = (
                dict(status="insufficient", claims=[], missing_info=["资料未写借用费用。"])
                if gap
                else resolve_answer(raw, catalog, payload)
            )
            run = dict(
                request_id=key,
                question=working,
                state="completed",
                qa_mode="fixed",
                corpus_id="synthetic-corpus",
                engine_request=binding,
                sent_catalog=catalog,
                sent_payload=payload,
                raw_response=raw,
                answer=answer,
                model_calls=[],
                agent_process=[],
            )
            runs[key] = run
            receipt["rows"].append(
                dict(
                    case_id=case["id"],
                    turn_id=turn["id"],
                    request_id=rid,
                    question_sha256=judge.sha(turn["question"].encode()),
                    working_question_sha256=judge.sha(working.encode()),
                    run_sha256=digest(run),
                    wire_result_sha256="2" * 64,
                    wire_model_usage_sha256="3" * 64,
                    wire_receipt_sha256="4" * 64,
                    history=[
                        dict(
                            role=h.role,
                            content_sha256=judge.sha(h.content.encode()),
                            request_id=h.request_id,
                        )
                        for h in judge.k8_pair_transport.next_history(earlier)
                    ],
                )
            )
            text = "\n".join([c["text"] for c in answer["claims"]] + list(answer["missing_info"]))
            receipt["rows"][-1]["assistant_text_sha256"] = judge.sha(text.encode())
            earlier.append((turn["question"], text, rid))
    settings = LocalSettings(
        llm_provider="openai_compatible",
        llm_base_url="https://api.openai.com/v1",
        model_alias=judge.MODEL,
        llm_reasoning_effort="low",
        llm_send_temperature=False,
        llm_send_seed=False,
        context_tokens=131072,
        max_output_tokens=4096,
    )
    return plan, plan_sha, receipt, data, snap, mapping.manifest(), runs, settings


def prepare(example, **kwargs):
    plan, plan_sha, receipt, data, snap, sources, runs, settings = example
    return judge.prepare_units(
        plan,
        plan_sha,
        receipt,
        data,
        snap,
        sources,
        runs.__getitem__,
        settings,
        **kwargs,
    )


def test_prepare_keeps_real_working_question_and_zero_call_gaps(example):
    originals = deepcopy(example[6])
    result = prepare(example)
    assert result["budget"]["maximum_calls"] > result["budget"]["minimum_calls"]
    assert Decimal(result["budget"]["upper_cny"]) > 0
    assert example[6] == originals
    gap = [u for u in result["units"] if u["key"] == "c2/t1/fixed"]
    assert {u["kind"] for u in gap} == {"point", "safety"}
    point = next(u for u in gap if u["kind"] == "point")
    assert point["material"]["absence_scope"] and not point["material"]["sent_evidence"]
    assert point["material"]["answer"]["missing_info"]
    followup = next(u for u in result["units"] if u["key"] == "c3/t2/fixed")
    assert followup["material"]["question"] == example[3]["cases"][2]["turns"][1]["question"]
    assert followup["material"]["previous_questions"] == ["可借用的前提是什么？"]


@pytest.mark.parametrize("field", ["run_sha256", "question_sha256", "working_question_sha256"])
def test_changed_run_or_question_binding_is_rejected(example, field):
    example[2]["rows"][0][field] = "0" * 64
    with pytest.raises(ValueError):
        prepare(example)


@pytest.mark.parametrize(
    "field", ["wire_result_sha256", "wire_model_usage_sha256", "wire_receipt_sha256"]
)
def test_wire_bindings_are_mandatory_before_preparation(example, field):
    del example[2]["rows"][0][field]
    with pytest.raises(ValueError, match="WIRE_BINDING_MISSING_OR_INVALID"):
        prepare(example)


def test_standard_tier_and_cache_write_ceiling_are_explicit(example):
    prepared = prepare(example)
    payload = judge.request_of(prepared["units"][0], example[-1])
    wire = judge.StandardTerraGateway(example[-1])._snapshot(payload)
    assert wire["service_tier"] == "default"
    assert judge.charge(1_000_000, 1_000_000) == Decimal("50")


def test_history_order_missing_or_forged_assistant_reference_is_rejected(example):
    row = example[2]["rows"][-1]
    row["history"] = []
    with pytest.raises(ValueError, match="HISTORY_ORDER_MISMATCH"):
        prepare(example)
    row["history"] = [dict(role="assistant", request_id="unrelated", content_sha256="a" * 64)]
    with pytest.raises(ValueError, match="HISTORY_REQUEST_UNBOUND"):
        prepare(example)


def test_actual_assistant_history_content_and_raw_file_bytes_are_bound(example):
    row = example[2]["rows"][-1]
    row["history"][1]["content_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="HISTORY_ORDER_MISMATCH"):
        prepare(example)
    row["history"][1]["content_sha256"] = example[2]["rows"][-2]["assistant_text_sha256"]
    raw = {key: json.dumps(run).encode() for key, run in example[6].items()}
    first = example[2]["rows"][0]
    key = judge.run_key(example[2]["workspace_id"], first["request_id"])
    first["raw_run_sha256"] = judge.sha(raw[key])
    prepare(example, load_raw=raw.__getitem__)
    raw[key] += b"\n"  # Same JSON value, different exact RunStore file bytes.
    with pytest.raises(ValueError, match="RAW_RUN_DIGEST_MISMATCH"):
        prepare(example, load_raw=raw.__getitem__)


def test_go_history_window_accepts_only_the_selected_ten_pairs_and_byte_limit():
    previous = [(f"question-{i}", "answer", f"request-{i}") for i in range(11)]
    current = {"question": "current question"}
    run = {"question": current["question"]}
    history = judge.k8_pair_transport.next_history(previous)
    assert len(history) == 20 and history[0].content == "question-1"
    row = {
        "working_question_sha256": judge.sha(run["question"].encode()),
        "history": [
            {
                "role": h.role,
                "content_sha256": judge.sha(h.content.encode()),
                "request_id": h.request_id,
            }
            for h in history
        ],
    }
    judge.check_history(row, previous, run, current)
    previous[-1] = (previous[-1][0], "a" * 65536, previous[-1][2])
    row["history"] = []
    judge.check_history(row, previous, run, current)


class SyntheticGateway:
    def __init__(
        self,
        settings,
        *,
        fail=False,
        consume_upper=False,
        contradict=False,
        overrun=False,
        uncertain=False,
    ):
        self.counter = judge.StandardTerraGateway(settings)
        self.calls, self.fail, self.consume_upper = [], fail, consume_upper
        self.contradict = contradict
        self.overrun = overrun
        self.uncertain = uncertain

    def measure_bounded(self, payload, **kwargs):
        return self.counter.measure_bounded(payload, **kwargs)

    def complete_bounded(self, payload, **control):
        self.calls.append(payload)
        if self.fail:
            raise RuntimeError("synthetic unknown transport outcome")
        schema = payload["response_format"]["json_schema"]["name"]
        verdict = "direct" if schema == "answer_relevance_v4" else "supported"
        reason = "synthetic evaluator fixture"
        if self.uncertain:
            verdict = "uncertain"
        if (
            self.contradict
            and schema != "answer_relevance_v4"
            and not payload["messages"][0]["content"].endswith(judge.quality_review.REJUDGE_NOTE)
        ):
            verdict, reason = "unsupported", "结论应为 supported"
        bound = self.measure_bounded(
            payload, **{k: v for k, v in control.items() if k != "observer"}
        )
        usage = (
            dict(prompt_tokens=bound["input_tokens"], completion_tokens=payload["max_tokens"])
            if self.consume_upper
            else dict(prompt_tokens=100, completion_tokens=20)
        )
        if self.overrun:
            usage = dict(
                prompt_tokens=bound["input_tokens"] + 1, completion_tokens=payload["max_tokens"]
            )
        return dict(
            choices=[
                dict(
                    finish_reason="stop",
                    message=dict(
                        content=json.dumps(
                            dict(verdict=verdict, reason=reason),
                        )
                    ),
                )
            ],
            usage=usage,
        ), bound


def test_score_uses_existing_v4_and_resume_never_repeats_a_completed_unit(example, tmp_path):
    prepared = prepare(example)
    gateway = SyntheticGateway(example[-1])
    output, ledger = tmp_path / "review.json", tmp_path / "fees.json"
    result = judge.score(prepared, example[-1], output, ledger, "60", gateway=gateway)
    assert result["execution"] == "completed"
    assert all(row["verifiable"] is True for row in result["rows"])
    calls = len(gateway.calls)
    assert calls == prepared["budget"]["minimum_calls"]
    judge.score(prepared, example[-1], output, ledger, "60", gateway=gateway)
    assert len(gateway.calls) == calls
    reservations = json.loads(ledger.read_text())["reservations"]
    assert len(reservations) == calls
    assert all(item["state"] == "settled" for item in reservations.values())


def test_exact_completed_payloads_are_explicitly_cached_across_arms(example, tmp_path):
    direct = prepare(example)
    gateway = SyntheticGateway(example[-1])
    ledger = tmp_path / "fees.json"
    judge.score(direct, example[-1], tmp_path / "direct.json", ledger, "60", gateway=gateway)
    calls = len(gateway.calls)
    example[2]["path"] = "gateway"
    paired = judge.score(
        prepare(example), example[-1], tmp_path / "gateway.json", ledger, "60", gateway=gateway
    )
    assert len(gateway.calls) == calls
    assert all(row["verifiable"] is True for row in paired["rows"])
    cached = [j for j in paired["judgments"] if j["kind"] != "safety"]
    assert all(
        j["decided_by"] == "cache" and j["cache_source"].startswith("direct:") for j in cached
    )


@pytest.mark.parametrize("during_rejudge", [False, True])
def test_interrupted_unit_keeps_reservation_and_is_not_replayed_on_resume(
    example, tmp_path, during_rejudge
):
    class InterruptingGateway(SyntheticGateway):
        def complete_bounded(self, payload, **control):
            if len(self.calls) == 1:
                self.calls.append(payload)
                raise KeyboardInterrupt
            return super().complete_bounded(payload, **control)

    prepared = prepare(example)
    interrupted = InterruptingGateway(example[-1], contradict=during_rejudge)
    output, ledger = tmp_path / "review.json", tmp_path / "fees.json"
    with pytest.raises(KeyboardInterrupt):
        judge.score(prepared, example[-1], output, ledger, "60", gateway=interrupted)
    partial = json.loads(output.read_text())
    assert partial["judgments"][-1]["state"] == "started"
    assert partial["call_segments"] and (tmp_path / partial["call_segments"][0]).exists()
    resumed = SyntheticGateway(example[-1])
    result = judge.score(prepared, example[-1], output, ledger, "60", gateway=resumed)
    assert result["judgments"][0 if during_rejudge else 1]["state"] == "interrupted"
    assert len(resumed.calls) == prepared["budget"]["minimum_calls"] - (1 if during_rejudge else 2)
    assert result["rows"][0]["verifiable"] is None
    assert any(r["state"] == "reserved" for r in result["budget"]["reservations"].values())


def test_unknown_costs_are_held_and_failures_not_automatically_retried(example, tmp_path):
    prepared = prepare(example)
    gateway = SyntheticGateway(example[-1], fail=True)
    output, ledger = tmp_path / "review.json", tmp_path / "fees.json"
    result = judge.score(prepared, example[-1], output, ledger, "60", gateway=gateway)
    assert all(row["verifiable"] is None for row in result["rows"])
    calls = len(gateway.calls)
    judge.score(prepared, example[-1], output, ledger, "60", gateway=gateway)
    assert len(gateway.calls) == calls
    reservations = json.loads(ledger.read_text())["reservations"]
    assert all(
        item["state"] == "reserved" and "actual_cny" not in item for item in reservations.values()
    )


def test_usage_above_prepared_bound_stops_the_whole_batch(example, tmp_path):
    prepared = prepare(example)
    gateway = SyntheticGateway(example[-1], overrun=True)
    result = judge.score(
        prepared,
        example[-1],
        tmp_path / "review.json",
        tmp_path / "fees.json",
        "60",
        gateway=gateway,
    )
    assert result["execution"] == "budget_safety_stop"
    assert len(gateway.calls) == 1
    assert all(row["verifiable"] is None for row in result["rows"])
    assert next(iter(result["budget"]["reservations"].values()))["state"] == "settled"
    assert result["budget"]["reconciliation_required"]
    with pytest.raises(ValueError, match="BUDGET_RECONCILIATION_REQUIRED"):
        judge.CnyBudget(tmp_path / "fees.json", "60").reserve("another-call", "1")


def test_normal_uncertain_is_a_completed_strict_failure(example, tmp_path):
    result = judge.score(
        prepare(example),
        example[-1],
        tmp_path / "review.json",
        tmp_path / "fees.json",
        "60",
        gateway=SyntheticGateway(example[-1], uncertain=True),
    )
    assert all(row["verifiable"] is False and row["strict_uncertain"] for row in result["rows"])
    assert all(row["review_state"] == "completed" for row in result["rows"])


def test_budget_unavailable_for_rejudge_remains_pending_and_never_replays_first(example, tmp_path):
    prepared = prepare(example)
    limit = prepared["units"][0]["requests"][0]["upper_cny"]
    gateway = SyntheticGateway(example[-1], consume_upper=True, contradict=True)
    output, ledger = tmp_path / "review.json", tmp_path / "fees.json"
    result = judge.score(prepared, example[-1], output, ledger, limit, gateway=gateway)
    assert len(gateway.calls) == 1
    assert result["judgments"][0]["state"] == "failed"
    assert result["judgments"][0]["call_failure"]
    assert result["rows"][0]["verifiable"] is None
    judge.score(prepared, example[-1], output, ledger, limit, gateway=gateway)
    assert len(gateway.calls) == 1


def test_partial_judgments_never_make_a_whole_turn_pass(example, tmp_path):
    prepared = prepare(example)
    first = prepared["units"][0]
    one_attempt = Decimal(first["requests"][0]["upper_cny"])
    prepared["sha256"] = digest({k: v for k, v in prepared.items() if k != "sha256"})
    gateway = SyntheticGateway(example[-1], consume_upper=True)
    result = judge.score(
        prepared,
        example[-1],
        tmp_path / "review.json",
        tmp_path / "fees.json",
        one_attempt,
        gateway=gateway,
    )
    assert result["execution"] == "budget_exhausted"
    assert all(row["verifiable"] is None for row in result["rows"])


def test_preparation_includes_larger_rejudge_prompt_and_reserves_every_attempt(example, tmp_path):
    prepared = prepare(example)
    first = prepared["units"][0]["requests"]
    assert first[1]["input_tokens_upper"] > first[0]["input_tokens_upper"]
    gateway = SyntheticGateway(example[-1], consume_upper=True, contradict=True)
    result = judge.score(
        prepared,
        example[-1],
        tmp_path / "review.json",
        tmp_path / "fees.json",
        prepared["budget"]["upper_cny"],
        gateway=gateway,
    )
    assert result["execution"] == "completed"
    assert all(row["verifiable"] is True for row in result["rows"])
    assert len(gateway.calls) == prepared["budget"]["maximum_calls"]
    occupied = sum(Decimal(r["actual_cny"]) for r in result["budget"]["reservations"].values())
    assert occupied == Decimal(prepared["budget"]["upper_cny"])


def test_two_budget_owners_share_reservations_and_limit_is_not_silently_changed(tmp_path):
    path = tmp_path / "fees.json"
    first, second = judge.CnyBudget(path, "1"), judge.CnyBudget(path, "1")
    first.reserve("call-1", ".7")
    with pytest.raises(ValueError, match="JUDGE_BUDGET_EXHAUSTED"):
        second.reserve("call-2", ".4")
    first.settle("call-1", ".2")
    second.reserve("call-2", ".4")
    with pytest.raises(ValueError, match="BUDGET_IDENTITY_CHANGED"):
        judge.CnyBudget(path, "60").reserve("call-3", "1")


def test_scored_receipt_destination_is_checked_before_any_paid_score(
    example, tmp_path, monkeypatch
):
    plan, _, receipt, data, snap, sources, runs, settings = example
    plan["suite"] = "main"
    files = {
        "plan": plan,
        "receipt": receipt,
        "snapshot": snap,
        "source-records": sources,
        "candidates": data,
    }
    paths = {}
    for name, value in files.items():
        paths[name] = tmp_path / (name + ".json")
        paths[name].write_text(json.dumps(value), encoding="utf-8")
    receipt["plan_sha256"] = judge.sha(paths["plan"].read_bytes())
    paths["receipt"].write_text(json.dumps(receipt), encoding="utf-8")
    monkeypatch.setattr(judge, "prepare_plan", lambda *a, **k: plan)
    monkeypatch.setattr(judge, "load_settings", lambda *a: settings)

    class FixtureStore:
        directory = tmp_path

        def __init__(self, *args):
            pass

        load = staticmethod(runs.__getitem__)

    monkeypatch.setattr(judge, "RunStore", FixtureStore)
    monkeypatch.setattr(judge, "score", lambda *a, **k: pytest.fail("paid score must not start"))
    destination = tmp_path / "scored-receipt.json"
    destination.write_text("existing receipt", encoding="utf-8")
    argv = []
    for name in ("receipt", "plan", "snapshot", "source-records"):
        argv.extend(["--" + name, str(paths[name])])
    argv.extend(
        [
            "--package",
            str(tmp_path),
            "--run-store",
            str(tmp_path),
            "--config",
            "unused.toml",
            "--output",
            str(tmp_path / "score.json"),
            "--score",
            "--budget-cny",
            "60",
            "--ledger",
            str(tmp_path / "fees.json"),
            "--scored-receipt",
            str(destination),
        ]
    )
    assert judge.main(argv) == 2
    assert destination.read_text() == "existing receipt"
