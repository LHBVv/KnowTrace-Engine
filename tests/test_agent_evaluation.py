"""Offline comparison reports: observations, missing data and strict identities."""

import hashlib
import io
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_agent_comparison import comparison as driver

from kb_agent.agents.loop import AgentLimits
from kb_agent.config import LocalSettings
from kb_agent.evaluation import agent, runner
from kb_agent.evaluation.agent_dataset import expand_materials
from kb_agent.evaluation.common import read_json
from kb_agent.model_assets import ROOT
from kb_agent.retrieval.models import model_fingerprint, query_prompt


@pytest.fixture
def sample():
    settings = LocalSettings()
    data, dataset_hash = read_json(ROOT / "eval/agent_synthetic.json", settings)
    _, corpus_hash = expand_materials(data)
    identity = dict(
        generation_sha256="1" * 64,
        runtime_assets=[["synthetic-runtime.zip", "2" * 64]],
        retrieval_assets_sha256="a" * 64,
        embedding_fingerprint=model_fingerprint(settings, query_prompt(settings.embedding_model)),
        context_tokens=4096,
        max_output_tokens=1024,
        embedding_model=settings.embedding_model,
        rerank_enabled=settings.rerank_enabled,
        retrieval_profile=settings.retrieval_profile,
        planner=vars(AgentLimits()),
        final_temperature=0.2,
        seed=42,
        question_seconds=600,
        planner_handles="request-local-aliases-v1",
        finish_decisions="evidence-sufficiency-v1",
        generation_and_runtime_verified=True,
        server_args=[
            "synthetic/llama-server.exe",
            "--offline",
            "-m",
            "synthetic/model.gguf",
            "--alias",
            "synthetic-model",
            "--host",
            "127.0.0.1",
            "--port",
            "8080",
            "-c",
            "4096",
            "-np",
            "1",
            "-ngl",
            "99",
            "--n-cpu-moe",
            "28",
            "--fit",
            "off",
            "-b",
            "256",
            "-ub",
            "128",
            "--cache-ram",
            "0",
            "--jinja",
            "--no-webui",
            "--no-slots",
        ],
        **dict.fromkeys(agent.EXPERIMENTS[:-1], "b" * 64),
    )
    raw = dict(
        dataset_sha256=dataset_hash,
        expanded_documents_sha256=corpus_hash,
        synthetic_only=True,
        rounds=1,
        execution="completed",
        frozen_identity_check="passed",
        selected_case_ids=[c["id"] for c in data["cases"][:2]],
        order="alternating within question, question order frozen",
        identity=identity,
        evaluation_mode=dict(memory="none", network="disabled"),
        planning_diagnostics=False,
        library=dict(corpus_id="corpus-synthetic"),
        cleanup=dict(worker="stopped", model="stopped", tasks="stopped"),
        cases=[],
    )
    for ordinal, case in enumerate(data["cases"][:2]):
        order = ("fixed", "agent") if ordinal == 0 else ("agent", "fixed")
        for strategy in order:
            rid = f"{len(raw['cases']) + 1:032x}"
            task = dict(
                task_id=rid,
                state="completed",
                error_code=None,
                requires_restart=False,
                result=dict(request_id=rid, status="supported"),
            )
            stored = dict(
                corpus_id="corpus-synthetic",
                retrieval=dict(index=identity["embedding_fingerprint"]),
                sent_payload=dict(messages=[dict(role="system", content="synthetic final")]),
                model_call=dict(input_tokens=1500, output_budget=1024),
                trace=[dict(stage="agent_plan", step=i) for i in (1, 2)]
                if strategy == "agent"
                else [],
            )
            if strategy == "agent":
                stored["agent"] = dict(protocol="readonly-agent-v1", mode="agent")
            raw["cases"].append(
                driver.case_record(
                    task,
                    stored,
                    case,
                    strategy,
                    100 * (len(raw["cases"]) + 1),
                    order,
                    identity,
                    "corpus-synthetic",
                )
            )
    # Match the real driver's JSON boundary, including tuple/list normalization.
    return data, dataset_hash, json.loads(json.dumps(raw))


def test_replay_reports_task_outcomes_not_semantics_or_reserved_usage(sample):
    data, sha, raw = sample
    report = agent.replay(data, sha, raw)
    assert report["complete_for_comparison"]
    fixed, planned = report["metrics"]["fixed"], report["metrics"]["agent"]
    assert fixed["completion_rate"] == planned["completion_rate"] == 1
    assert fixed["wall_ms"] == dict(p50=100, p95=400)
    assert planned["wall_ms"] == dict(p50=200, p95=300)
    assert planned["recorded_planning_steps"] == 4
    assert planned["fallback_known"] == 2 and planned["fallback_rate"] == 0
    assert fixed["fallback_count"] is None
    for key in (
        "actual_input_tokens",
        "actual_output_tokens",
        "model_calls",
        "web_usage",
        "tool_validity",
        "tool_accuracy",
        "semantic_quality",
    ):
        assert fixed[key] is planned[key] is None
    encoded = json.dumps(report, ensure_ascii=False)
    assert data["cases"][0]["question"] not in encoded
    assert data["cases"][0]["checks"][0]["text"] not in encoded
    assert str(ROOT) not in encoded


def test_failed_partial_run_preserves_unknown_slots_and_fallback(sample):
    data, sha, raw = sample
    raw["execution"] = "failed"
    raw["cases"] = raw["cases"][:2]
    row = raw["cases"][1]
    row.update(
        state="failed",
        error_code="LLM_TIMEOUT",
        requires_restart=True,
        result=None,
        agent=None,
        model_call=None,
        trace=[dict(stage="agent_stop", error_code="LLM_TIMEOUT")],
    )
    report = agent.replay(data, sha, raw)
    assert not report["complete_for_comparison"]
    assert [r["state"] for r in report["cases"]] == [
        "completed",
        "failed",
        "unrecorded",
        "unrecorded",
    ]
    metrics = report["metrics"]["agent"]
    assert metrics["completion_rate"] == 0 and metrics["terminal_records"] == 1
    assert metrics["unrecorded"] == 1 and metrics["fallback_count"] is None
    assert metrics["recorded_planning_steps"] == 0  # Recorded events, not all attempts.
    assert all(report["cases"][i]["wall_ms"] is None for i in (2, 3))


@pytest.mark.parametrize("error", ["record_error", "result_read_error", "identity_error"])
def test_unavailable_record_cannot_be_baseline_or_count_as_completed(sample, error):
    data, sha, raw = sample
    raw["cases"][1][error] = "SYNTHETIC_FAILED"
    raw["cases"][1]["trace"] = []
    report = agent.replay(data, sha, raw)
    assert not report["complete_for_comparison"]
    assert report["cases"][1]["recorded_planning_steps"] is None
    assert report["metrics"]["agent"]["completion_rate"] == 0.5


@pytest.mark.parametrize(
    "change",
    [
        "missing",
        "duplicate",
        "reorder",
        "case_order",
        "strategy",
        "selected_duplicate",
        "corpus",
        "index",
        "bool_time",
        "negative_time",
        "duplicate_step",
        "error_on_completed",
        "missing_error",
        "wrong_cancel",
        "step_bool",
    ],
)
def test_invalid_observation_is_rejected(sample, change):
    data, sha, raw = sample
    row = raw["cases"][1]
    if change == "missing":
        raw["cases"].pop(1)
        raw["execution"] = "failed"
    elif change == "duplicate":
        raw["cases"][1] = raw["cases"][0]
    elif change == "reorder":
        raw["cases"][0], raw["cases"][1] = raw["cases"][1], raw["cases"][0]
    elif change == "case_order":
        row["order_in_pair"] = 1
    elif change == "strategy":
        row["strategy"] = "fixed"
    elif change == "selected_duplicate":
        raw["selected_case_ids"].append("direct")
    elif change == "corpus":
        row["expected_corpus_id"] = row["corpus_id"] = "other"
    elif change == "index":
        row["index_fingerprint"] = {}
    elif change in {"bool_time", "negative_time"}:
        row["wall_ms"] = True if change == "bool_time" else -1
    elif change == "duplicate_step":
        row["trace"].append(row["trace"][0])
    elif change == "error_on_completed":
        row["error_code"] = "QA_FAILED"
    elif change == "missing_error":
        row["state"] = "failed"
    elif change == "wrong_cancel":
        row.update(state="cancelled", error_code="QA_FAILED")
    else:
        row["trace"][0]["step"] = True
    with pytest.raises(ValueError):
        agent.replay(data, sha, raw)


def test_odd_subset_keeps_original_strategy_order(sample):
    data, sha, raw = sample
    raw["selected_case_ids"] = ["two-sources"]
    raw["cases"] = raw["cases"][2:]
    report = agent.replay(data, sha, raw)
    assert [r["strategy"] for r in report["cases"]] == ["agent", "fixed"]


def test_comparison_ignores_ephemeral_addresses_but_requires_explicit_prompt_changes(sample):
    data, sha, raw = sample
    before = agent.replay(data, sha, raw)
    args = raw["identity"]["server_args"]
    args[0] = "other/runtime/llama-server.exe"
    for key, value in (
        ("-m", "other/model.gguf"),
        ("--alias", "random-local"),
        ("--port", "12345"),
    ):
        args[args.index(key) + 1] = value
    assert agent.comparison(agent.replay(data, sha, raw), before)["status"] == "comparable"
    raw["identity"]["planner_prompt_sha256"] = "c" * 64
    current = agent.replay(data, sha, raw)
    assert agent.comparison(current, before)["status"] == "incompatible"
    assert agent.comparison(current, before, ["planner_prompt_sha256"])["experiment_changes"] == [
        "planner_prompt_sha256"
    ]
    args[args.index("-ngl") + 1] = "0"
    assert (
        agent.comparison(agent.replay(data, sha, raw), before, ["planner_prompt_sha256"])["status"]
        == "incompatible"
    )


@pytest.mark.parametrize("change", ["duplicate", "missing", "unknown"])
def test_server_option_normalization_rejects_ambiguous_inputs(sample, change):
    data, sha, raw = sample
    args = raw["identity"]["server_args"]
    args.extend(
        ["--alias", "another"]
        if change == "duplicate"
        else ["--model"]
        if change == "missing"
        else ["--unknown"]
    )
    with pytest.raises(ValueError):
        agent.replay(data, sha, raw)


def test_operational_regression_and_missing_mode_do_not_pass_baseline(sample):
    data, sha, raw = sample
    before = agent.replay(data, sha, raw)
    raw["cases"][1]["agent"]["mode"] = "fallback"
    raw["cases"][1]["trace"].append(dict(stage="agent_fallback"))
    compared = agent.comparison(agent.replay(data, sha, raw), before)
    assert compared["operational_regressions"] == [dict(case_id="direct", strategy="agent")]
    del raw["evaluation_mode"]
    current = agent.replay(data, sha, raw)
    assert not current["complete_for_comparison"]
    assert agent.comparison(current, before)["status"] == "incompatible"


@pytest.mark.parametrize(
    "key,value",
    [
        ("context_tokens", True),
        ("max_output_tokens", 4096),
        ("planner", {}),
        ("runtime_assets", []),
        ("generation_sha256", "unknown"),
        ("embedding_fingerprint", {}),
        ("rerank_enabled", 1),
    ],
)
def test_malformed_identity_cannot_become_a_complete_baseline(sample, key, value):
    data, sha, raw = sample
    raw["identity"][key] = value
    with pytest.raises(ValueError):
        agent.replay(data, sha, raw)


@pytest.mark.parametrize("key,value", [("-c", "2048"), ("--port", "70000")])
def test_ignored_address_or_context_must_still_be_valid(sample, key, value):
    data, sha, raw = sample
    args = raw["identity"]["server_args"]
    args[args.index(key) + 1] = value
    with pytest.raises(ValueError):
        agent.replay(data, sha, raw)


def test_diagnostic_instrumentation_is_bound_and_missing_is_unknown(sample):
    data, sha, raw = sample
    before = agent.replay(data, sha, raw)
    raw["planning_diagnostics"] = True
    assert agent.comparison(agent.replay(data, sha, raw), before)["status"] == "incompatible"
    del raw["planning_diagnostics"]
    assert not agent.replay(data, sha, raw)["complete_for_comparison"]
    raw["planning_diagnostics"] = 0
    with pytest.raises(ValueError):
        agent.replay(data, sha, raw)


def test_restart_required_cannot_be_complete_even_with_later_cleanup(sample):
    data, sha, raw = sample
    raw["cases"][-1].update(state="failed", error_code="LLM_TIMEOUT", requires_restart=True)
    report = agent.replay(data, sha, raw)
    assert not report["complete_for_comparison"]
    assert report["cases"][-1]["error_code"] == "LLM_TIMEOUT"
    assert report["cleanup"] == raw["cleanup"]


@pytest.mark.parametrize("change", ["protocol", "missing_fallback", "extra_fallback", "fixed"])
def test_agent_metadata_and_fallback_trace_must_agree(sample, change):
    data, sha, raw = sample
    row = raw["cases"][1]
    if change == "protocol":
        row["agent"]["protocol"] = "unknown"
    elif change == "missing_fallback":
        row["agent"]["mode"] = "fallback"
    elif change == "extra_fallback":
        row["trace"].append(dict(stage="agent_fallback"))
    else:
        raw["cases"][0]["trace"].append(dict(stage="agent_fallback"))
    with pytest.raises(ValueError):
        agent.replay(data, sha, raw)


@pytest.mark.parametrize(
    "name,count,expected",
    [
        (
            "agent_synthetic.json",
            8,
            "83e0d5458464e2fc672d349fa792c80f66dfa9e52666e6ada0607102bc7b3f2b",
        ),
        (
            "agent_holdout.json",
            12,
            "2f0ac62a6549ab473f971e79e8ca11aa60349b9244df7481a81f6b1afaacc3d8",
        ),
    ],
)
def test_original_fixture_bytes_are_frozen(name, count, expected):
    raw = (ROOT / "eval" / name).read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(raw).hexdigest() == expected
    original = json.loads(raw)
    expanded, _ = expand_materials(original)
    assert len(expanded["cases"]) == count and json.loads(raw) == original


def test_cli_recomputes_report_and_baseline_without_model_or_raw_content(sample):
    data, sha, raw = sample
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        settings = LocalSettings(eval_output_dir=root / "reports")
        path = root / "driver.json"
        raw["metrics"] = dict(completion_rate=999)  # Never trust supplied aggregates.
        path.write_text(json.dumps(raw), encoding="utf-8")
        assert read_json(path, LocalSettings())[0] == raw
        out, err = io.StringIO(), io.StringIO()
        with (
            patch.object(
                sys,
                "argv",
                ["evaluate", "--suite", "agent", "--responses", str(path), "--baseline", str(path)],
            ),
            patch.object(runner, "load_settings", return_value=settings),
        ):
            assert runner.main(protocol_stream=out, diagnostic_stream=err) == 0
        report = json.loads(Path(json.loads(out.getvalue())["report"]).read_text(encoding="utf-8"))
        assert report["metrics"]["agent"]["completion_rate"] == 1
        assert report["comparison"]["status"] == "comparable"
        assert data["cases"][0]["question"] not in json.dumps(report, ensure_ascii=False)
        path.write_text('{"version":1,"version":2}', encoding="utf-8")
        with pytest.raises(ValueError, match="Duplicate"):
            read_json(path, settings)
