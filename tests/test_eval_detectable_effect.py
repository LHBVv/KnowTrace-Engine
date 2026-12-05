"""Smallest change a set can show: synthetic rounds, numbers only (#119)."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "eval_detectable_effect", ROOT / "scripts/eval_detectable_effect.py"
)
effect = importlib.util.module_from_spec(spec)
spec.loader.exec_module(effect)


def test_identical_rounds_have_no_noise():
    rounds = [{"a": True, "b": False}, {"a": True, "b": False}]
    assert effect.noise(rounds, ["a", "b"]) == (0, 0)


def test_noise_reports_spread_and_largest_pass_rate_gap():
    rounds = [{"a": True, "b": True}, {"a": False, "b": True}]
    spread, gap = effect.noise(rounds, ["a", "b"])
    assert spread == pytest.approx(0.5)
    assert gap == pytest.approx(0.5)


def test_detectable_shrinks_with_questions_and_repeats():
    base = effect.detectable(0.4, 100)
    assert base == pytest.approx(2.8 * 0.4 / 10)
    assert effect.detectable(0.4, 400) == pytest.approx(base / 2)
    assert effect.detectable(0.4, 100, repeats=4) == pytest.approx(base / 2)


def test_pair_sd_averages_each_side_over_its_rounds():
    first = [{"a": True}, {"a": False}]
    second = [{"a": True}, {"a": True}]
    assert effect.pair_sd(first, second, ["a"]) == 0
