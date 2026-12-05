"""A process restart must not repeat an ambiguous paid request or forget its reserve."""

import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_k8_pairs as runner
from serve_k8_pairs import GenerationBudget

from kb_agent.llm.gateway import GatewayError


def test_unknown_call_keeps_reservation_across_reopen(tmp_path):
    path = tmp_path / "budget.sqlite3"
    budget = GenerationBudget(path, 4)
    call = budget.reserve(8192)
    budget.settle(call, {"usage_source": "unavailable"})
    budget = GenerationBudget(path, 4)
    with pytest.raises(GatewayError, match="LLM_TOKEN_BUDGET_EXCEEDED"):
        budget.reserve(8192)
    budget.settle(
        call,
        {"usage_source": "provider", "usage_prompt_tokens": 1000, "usage_completion_tokens": 20},
    )
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT amount, settled FROM calls").fetchone() == (3240, 1)
    budget.reserve(8192)


def test_checkpoint_never_overwrites_original_intent(tmp_path):
    path = tmp_path / "once.sent"
    runner.exclusive(path, {"request": 1})
    with pytest.raises(FileExistsError):
        runner.exclusive(path, {"request": 2})
    assert runner.read(path) == {"request": 1}


def test_runners_share_the_engine_limit_and_stop_on_usage_above_reservation(tmp_path):
    observations = tmp_path / "observations"
    observations.mkdir()
    path = observations / "generation.sqlite3"
    budget = GenerationBudget(path, 4)
    with pytest.raises(ValueError, match="recorded limit"):
        GenerationBudget(path, 60)
    runner.check_budget(tmp_path, 512)
    call = budget.reserve(512)
    with pytest.raises(runner.Paused):
        runner.check_budget(tmp_path, 512)
    budget.settle(
        call,
        {
            "usage_source": "provider",
            "usage_prompt_tokens": 2_000_000,
            "usage_completion_tokens": 0,
        },
    )
    with pytest.raises(GatewayError):
        budget.reserve(512)


def test_alternate_direct_port_records_its_actual_configuration(tmp_path):
    main = tmp_path / "engine.toml"
    alternate = tmp_path / "reference-engine.toml"
    main.write_text("grpc_port = 15052\n", encoding="utf8")
    alternate.write_text("grpc_port = 15053\n", encoding="utf8")
    settings = runner.load_settings(main)
    target = "127.0.0.1:15053"
    assert runner.direct_endpoint(tmp_path, settings, target, None) == target
    binding = runner.read(tmp_path / "direct-runtime-15053.json")
    assert binding["deployed_config_sha256"] == runner.sha(alternate.read_bytes())
    assert binding["engine_config_sha256"] == runner.sha(main.read_bytes())
    alternate.write_text("grpc_port = 15053\nmax_output_tokens = 17\n", encoding="utf8")
    with pytest.raises(ValueError, match="identical settings"):
        runner.direct_endpoint(tmp_path, settings, target, alternate)
