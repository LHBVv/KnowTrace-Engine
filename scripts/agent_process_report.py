"""Agent process section of the report card, recomputed from stored runs (#116).

Reads a ``runs.txt`` (``n label strategy split exit directory``) and each agent run's stored
trajectories; no model is called. Holdout turns count in totals only: they are never split by
question or by task. Writes numbers and question ids only.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kb_agent.evaluation.process_metrics import quadrants, summarize, turn_process  # noqa: E402

MARK_BEGIN, MARK_END = "<!-- process:begin -->", "<!-- process:end -->"
TASKS = (("lookup", "单点查询"), ("matrix", "跨公司或跨期"), ("open", "链式追问"))
SIGNS = (
    ("turns", "轮次", "{:,}"),
    ("pass_rate", "可核对通过率", "{:.1%}"),
    ("autonomous", "自主完成率（没有退回固定流程）", "{:.1%}"),
    ("fit_rate", "工具选择符合题型", "{:.1%}"),
    ("steps", "每轮步数", "{:.2f}"),
    ("step_share", "步数占预算", "{:.1%}"),
    ("token_share", "规划 token 占预算", "{:.1%}"),
    ("duplicate_rate", "重复调用率（同工具同参数）", "{:.1%}"),
    ("idle_rate", "空转率（没带来新位置的步）", "{:.1%}"),
    ("unused_read_rate", "读了没选的比例", "{:.1%}"),
    ("selected", "自主完成时自选证据条数", "{:.2f}"),
    ("top_up", "补读加入的证据条数", "{:.2f}"),
    ("topped_up_turns", "发生补读的轮次比例", "{:.1%}"),
)


def rows_of(directory, review, labels):
    """One row per judged turn of a run."""
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    judged = json.loads((directory / review).read_text(encoding="utf-8"))
    passed = {
        tuple(r["key"].split("/")[:2]): bool(r["verifiable"]) for r in judged["verifiable"]["rows"]
    }
    planner = report["identity"]["planner"]
    rows = []
    for case in report["cases"]:
        key = case["case_id"], case["turn_id"]
        run = case.get("run") or {}
        if key in passed and key in labels:
            rows.append(
                dict(
                    key=key,
                    task=labels[key]["task"],
                    passed=passed[key],
                    process=turn_process(
                        run, labels[key]["task"], planner["max_steps"], planner["max_tokens"]
                    ),
                )
            )
    return rows


def load(options):
    labels = {
        (r["case"], r["turn"]): r
        for r in json.loads(Path(options.labels).read_text(encoding="utf-8"))["rows"]
    }
    arms = defaultdict(lambda: defaultdict(list))
    for line in Path(options.runs).read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) == 6 and fields[4] == "0" and fields[2] == "agent":
            arms[fields[1]][fields[3]] += rows_of(Path(fields[5]), options.review, labels)
    return arms


def cell(value, style):
    return "—" if value is None else style.format(value)


def main_table(summaries):
    names = list(summaries)
    lines = ["| 指标 | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for key, title, style in SIGNS:
        cells = [cell(summaries[name][key], style) for name in names]
        lines.append(f"| {title} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def task_table(arms):
    lines = [
        "| 题型 | 配置 | 轮次 | 通过率 | 自主完成 | 工具符合 | 每轮步数 | 空转率 | 读了没选 | 关系工具调用 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for task, title in TASKS:
        for name, splits in arms.items():
            rows = [row for row in splits["regression"] if row["task"] == task]
            s = summarize(rows)
            lines.append(
                f"| {title} | {name} | {s['turns']} | {cell(s['pass_rate'], '{:.1%}')} | "
                f"{cell(s['autonomous'], '{:.1%}')} | {cell(s['fit_rate'], '{:.1%}')} | "
                f"{cell(s['steps'], '{:.2f}')} | {cell(s['idle_rate'], '{:.1%}')} | "
                f"{cell(s['unused_read_rate'], '{:.1%}')} | {s['tools'].get('relation_lookup', 0)} |"
            )
    return "\n".join(lines)


def counts_table(summaries, field):
    names = list(summaries)
    keys = sorted(
        {key for s in summaries.values() for key in s[field]},
        key=lambda k: -sum(s[field].get(k, 0) for s in summaries.values()),
    )
    lines = ["| 项目 | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for key in keys:
        lines.append(
            f"| {key} | "
            + " | ".join(f"{s[field].get(key, 0):,}" for s in summaries.values())
            + " |"
        )
    return "\n".join(lines)


def quadrant_table(arms):
    lines = [
        "| 配置 | 过程好且答对 | 过程好但答错 | 过程差但答对 | 过程差且答错 | 过程差时的通过率 | 过程好时的通过率 |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, splits in arms.items():
        q = quadrants([row for rows in splits.values() for row in rows])
        good = q["good_right"] + q["good_wrong"]
        bad = q["bad_right"] + q["bad_wrong"]
        lines.append(
            f"| {name} | {q['good_right']} | {q['good_wrong']} | {q['bad_right']} | {q['bad_wrong']} | "
            f"{q['bad_right'] / bad:.1%} | {q['good_right'] / good:.1%} |"
        )
    return "\n".join(lines)


def build(options):
    arms = load(options)
    summaries = {
        name: summarize([row for rows in splits.values() for row in rows])
        for name, splits in arms.items()
    }
    repeated = Counter()
    for name, splits in arms.items():
        # Regression only: the holdout is never read question by question.
        for row in splits["regression"]:
            if row["process"]["mode"] == "fallback":
                repeated[name, row["key"]] += 1
    sticky = {
        name: sorted(k for (n, k), count in repeated.items() if n == name and count == 3)
        for name in arms
    }
    return "\n\n".join(
        [
            MARK_BEGIN,
            "## Agent 过程（#116）",
            "从已存的运行轨迹离线算，全部程序判定，没有新跑模型，也没有评委打分。过程好＝没有退回"
            "固定流程、工具符合题型、没有重复调用、没有空转。工具符合题型的规则：单点查询要有检索"
            "和读取；跨公司或跨期要用逐份查找或做不同的检索；链式追问要用关系工具或做不同的检索。"
            "分题型只看回归集，留出集只进总数。",
            "### 总表（三轮，回归加留出）",
            main_table(summaries),
            "### 按题型（回归集）",
            task_table(arms),
            "### 退回固定流程的原因（次数）",
            counts_table(summaries, "fallbacks"),
            "### 工具调用次数",
            counts_table(summaries, "tools"),
            "### 过程与结果",
            quadrant_table(arms),
            "三轮都退回固定流程的回归题："
            + "；".join(
                f"{name} {len(keys)} 轮（{', '.join('/'.join(k) for k in keys[:12])}"
                f"{' 等' if len(keys) > 12 else ''}）"
                for name, keys in sticky.items()
            ),
            MARK_END,
        ]
    )


def insert_section(path, section):
    """Put the section at the end of a report, or replace the one written before."""
    target = Path(path)
    text = target.read_text(encoding="utf-8")
    if MARK_BEGIN in text:
        head, rest = text.split(MARK_BEGIN, 1)
        text = head.rstrip() + "\n\n" + section + "\n" + rest.split(MARK_END, 1)[1].lstrip()
    else:
        text = text.rstrip() + "\n\n" + section + "\n"
    target.write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument(
        "--labels", type=Path, default=ROOT / "eval" / "public_filings" / "task-labels-v1.5.json"
    )
    parser.add_argument("--review", default="cloud-review-terra-v4.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--insert-into", type=Path, nargs="*", default=[])
    options = parser.parse_args()
    section = build(options)
    Path(options.output).write_text(section + "\n", encoding="utf-8")
    for path in options.insert_into:
        insert_section(path, section)
    print(section)
    return 0


if __name__ == "__main__":
    sys.exit(main())
