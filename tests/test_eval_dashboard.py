"""Static dashboard: pages from a synthetic run, nothing external, holdout text stays out (#122)."""

import importlib.util
import json
import re
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "build_eval_dashboard", ROOT / "scripts/build_eval_dashboard.py"
)
dashboard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dashboard)


def write_run(directory, cases):
    directory.mkdir()
    report = dict(
        cases=[
            dict(
                case_id=case,
                turn_id="t1",
                wall_ms=1000,
                result=dict(status="supported", claims=[dict(text=f"答案<{case}>", citations=[])]),
                run=dict(
                    question=f"问题{case}",
                    agent=dict(mode="agent"),
                    agent_process=[dict(action=dict(tool="keyword_search"))],
                ),
            )
            for case in cases
        ]
    )
    review = dict(
        verifiable=dict(rows=[dict(key=f"{c}/t1/fixed", verifiable=v) for c, v in cases.items()]),
        judgments=[
            dict(key=f"{c}/t1/fixed", kind="assertion", verdict="unsupported", reason="缺依据")
            for c, v in cases.items()
            if not v
        ],
    )
    (directory / "report.json").write_text(json.dumps(report), encoding="utf-8")
    (directory / "review.json").write_text(json.dumps(review), encoding="utf-8")


def make(tmp_path):
    write_run(tmp_path / "a", dict(q1=True, q2=False))
    write_run(tmp_path / "b", dict(q1=True, q2=True))
    write_run(tmp_path / "h", dict(secret=True))
    runs = tmp_path / "runs.txt"
    runs.write_text(
        f"1 fixed fixed regression 0 {tmp_path / 'a'}\n"
        f"2 agent agent regression 0 {tmp_path / 'b'}\n"
        f"3 fixed fixed holdout 0 {tmp_path / 'h'}\n",
        encoding="utf-8",
    )
    topic = tmp_path / "t.md"
    topic.write_text("## 权衡\n\n| 甲 | 乙 |\n|---|---|\n| 1 | <b> |\n", encoding="utf-8")
    out = tmp_path / "site"
    options = SimpleNamespace(runs=runs, review="review.json", topic=[f"权衡={topic}"], output=out)
    return dashboard.build(options), out


def test_three_kinds_of_page_are_written(tmp_path):
    count, out = make(tmp_path)
    assert count == 2
    assert (out / "index.html").is_file() and (out / "compare.html").is_file()
    assert (out / "q" / "q2-t1.html").is_file()
    assert (out / "topic-权衡.html").is_file()


def test_nothing_on_a_page_reaches_the_network(tmp_path):
    _, out = make(tmp_path)
    for path in out.rglob("*.html"):
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"https?://|<script|@import", text), path


def test_holdout_counts_in_totals_but_has_no_question_page(tmp_path):
    _, out = make(tmp_path)
    assert not (out / "q" / "secret-t1.html").exists()
    assert "问题secret" not in "".join(p.read_text(encoding="utf-8") for p in out.rglob("*.html"))
    assert "holdout" in (out / "index.html").read_text(encoding="utf-8")


def test_text_from_runs_is_escaped_and_failures_show_the_judge(tmp_path):
    _, out = make(tmp_path)
    text = (out / "q" / "q2-t1.html").read_text(encoding="utf-8")
    assert "答案&lt;q2&gt;" in text and "缺依据" in text and "keyword_search" in text
    assert "&lt;b&gt;" in (out / "topic-权衡.html").read_text(encoding="utf-8")


def test_a_small_gap_is_not_called_a_result():
    arms = dict(a={("q", "t1"): [True]}, b={("q", "t1"): [True]})
    comparison = dashboard.pairs(arms)[0]
    assert comparison["p"] == 1.0 and comparison["gap"] == 0
