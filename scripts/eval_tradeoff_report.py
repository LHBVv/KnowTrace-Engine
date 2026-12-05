"""Quality against cost for the answering configurations, from runs already judged (#118).

Reads a ``runs.txt`` of finished runs (``n label strategy split exit directory``) and puts each
configuration's pass rate next to its latency, tokens and generation cost. No model is called.
A routed configuration is replayed: every turn takes the arm the routing rule would have sent
it to, in the same round, so its numbers are marked as replayed, never as a measured run.

Only numbers and question ids are written.
"""

import argparse
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kb_agent.qa.routing import route  # noqa: E402

PRICES = dict(input=1.0, output=2.0)  # CNY per million tokens, as the report card (#74)
BOOTSTRAP_ROUNDS, BOOTSTRAP_SEED = 10_000, 20261106
MARK_BEGIN, MARK_END = "<!-- tradeoff:begin -->", "<!-- tradeoff:end -->"


def read_runs(path):
    """label -> split -> run directories in file order; the i-th of each is round i."""
    arms = defaultdict(lambda: defaultdict(list))
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) == 6 and fields[4] == "0":
            arms[fields[1]][fields[3]].append(Path(fields[5]))
    return arms


def turn_usage(case):
    """Tokens of one turn's reported model calls."""
    reported = [
        c["usage"]
        for c in case.get("calls") or []
        if (c.get("usage") or {}).get("status") == "reported"
    ]
    return (
        sum(u["input_tokens"] for u in reported),
        sum(u["output_tokens"] for u in reported),
        len(case.get("calls") or []),
    )


def turn_rows(directory, review):
    """(case, turn) -> pass, wall time and tokens of every judged turn of one run."""
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    judged = json.loads((directory / review).read_text(encoding="utf-8"))
    passed = {
        tuple(row["key"].split("/")[:2]): bool(row["verifiable"])
        for row in judged["verifiable"]["rows"]
    }
    rows = {}
    for case in report["cases"]:
        key = case["case_id"], case["turn_id"]
        if key in passed:
            tokens_in, tokens_out, calls = turn_usage(case)
            rows[key] = dict(
                passed=passed[key],
                wall_ms=case["wall_ms"],
                input_tokens=tokens_in,
                output_tokens=tokens_out,
                calls=calls,
            )
    return rows


def merged_rounds(arm, review):
    """One dict of turns per round, the splits of that round merged; turn -> row plus split."""
    result = []
    for i in range(min(len(directories) for directories in arm.values())):
        turns = {}
        for split, directories in arm.items():
            for key, row in turn_rows(directories[i], review).items():
                turns[key] = dict(row, split=split)
        result.append(turns)
    return result


def turn_cost(row, prices):
    return (
        row["input_tokens"] / 1e6 * prices["input"] + row["output_tokens"] / 1e6 * prices["output"]
    )


def percentile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, max(0, math.ceil(q * len(values)) - 1))]


def bootstrap(per_question, seed=BOOTSTRAP_SEED, rounds=BOOTSTRAP_ROUNDS):
    """95% interval of the mean, resampling questions: rounds of a question are not independent."""
    rng = random.Random(seed)
    n = len(per_question)
    means = sorted(sum(rng.choices(per_question, k=n)) / n for _ in range(rounds))
    return means[int(0.025 * rounds)], means[int(0.975 * rounds) - 1]


def figures(rounds, keys, prices):
    """A configuration's numbers on these turns, over its rounds."""
    rates = [sum(r[k]["passed"] for k in keys) / len(keys) for r in rounds]
    per_question = [sum(r[k]["passed"] for r in rounds) / len(rounds) for k in keys]
    walls = [r[k]["wall_ms"] / 1000 for r in rounds for k in keys]
    count = len(rounds) * len(keys)
    low, high = bootstrap(per_question)
    return dict(
        turns=len(keys),
        rounds=len(rounds),
        rate=sum(per_question) / len(per_question),
        rate_min=min(rates),
        rate_max=max(rates),
        ci_low=low,
        ci_high=high,
        p50=statistics.median(walls),
        p95=percentile(walls, 0.95),
        cost=sum(turn_cost(r[k], prices) for r in rounds for k in keys) / count,
        input_tokens=sum(r[k]["input_tokens"] for r in rounds for k in keys) / count,
        output_tokens=sum(r[k]["output_tokens"] for r in rounds for k in keys) / count,
        calls=sum(r[k]["calls"] for r in rounds for k in keys) / count,
    )


def replayed(fixed, agent, kinds):
    """The rounds a routing rule would have produced: ``lookup`` turns fixed, the rest agent."""
    return [
        {key: (f if kinds[key] == "lookup" else a[key]) for key, f in f_round.items() if key in a}
        for f_round, a in zip(fixed, agent, strict=True)
    ]


def sign_p(better, worse):
    n = better + worse
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(better, worse) + 1)) / 2**n)


def paired(base, other, keys):
    """Questions whose mean pass over the rounds went up or down, and the sign test."""
    better = worse = 0
    for key in keys:
        a = sum(r[key]["passed"] for r in base) / len(base)
        b = sum(r[key]["passed"] for r in other) / len(other)
        better, worse = better + (b > a), worse + (b < a)
    return dict(better=better, worse=worse, p=sign_p(better, worse))


def dominated(rows):
    """label -> the label that beats it: no worse on pass, cost and p50, better on one."""
    result = {}
    for label, row in rows.items():
        for other, candidate in rows.items():
            if other == label:
                continue
            no_worse = (
                candidate["rate"] >= row["rate"]
                and candidate["cost"] <= row["cost"]
                and candidate["p50"] <= row["p50"]
            )
            strictly = (
                candidate["rate"] > row["rate"]
                or candidate["cost"] < row["cost"]
                or candidate["p50"] < row["p50"]
            )
            if no_worse and strictly:
                result[label] = other
                break
    return result


def table(rows, names, kinds_of_number):
    beaten = dominated(rows)
    lines = [
        "| 配置 | 数字来源 | 可核对通过率 | 三轮范围 | 95% 区间 | 耗时 p50 / p95 | "
        "每题调用 | 每题 token（入 / 出） | 每题生成费用 | 前沿 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for label, row in rows.items():
        place = f"被“{names[beaten[label]]}”压过" if label in beaten else "在前沿上"
        lines.append(
            f"| {names[label]} | {kinds_of_number[label]} | {row['rate']:.1%} | "
            f"{row['rate_min']:.1%}–{row['rate_max']:.1%} | {row['ci_low']:.1%}–{row['ci_high']:.1%} | "
            f"{row['p50']:.1f} / {row['p95']:.1f} 秒 | {row['calls']:.1f} | "
            f"{row['input_tokens']:,.0f} / {row['output_tokens']:,.0f} | ¥{row['cost']:.4f} | {place} |"
        )
    return "\n".join(lines)


def chart(rows, names, title):
    """Cost against pass rate as a small SVG; one mark and one direct label per configuration."""
    width, height, left, right, top, bottom = 640, 360, 64, 150, 44, 48
    low = math.floor(min(r["ci_low"] for r in rows.values()) * 20) / 20
    high = math.ceil(max(r["ci_high"] for r in rows.values()) * 20) / 20
    top_cost = max(r["cost"] for r in rows.values()) * 1.15

    def x(cost):
        return left + cost / top_cost * (width - left - right)

    def y(rate):
        return top + (high - rate) / (high - low) * (height - top - bottom)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{title}" font-family="sans-serif" font-size="12">',
        f'<rect width="{width}" height="{height}" fill="#fff"/>',
        f'<text x="{left}" y="24" font-size="14" fill="#1f2328">{title}</text>',
    ]
    tick = low
    while tick <= high + 1e-9:
        parts.append(
            f'<line x1="{left}" x2="{width - right}" y1="{y(tick):.1f}" y2="{y(tick):.1f}" '
            'stroke="#e6e8eb"/>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{y(tick) + 4:.1f}" text-anchor="end" fill="#59636e">'
            f"{tick:.0%}</text>"
        )
        tick += 0.05
    step = 0.005
    tick = 0.0
    while tick <= top_cost:
        parts.append(
            f'<text x="{x(tick):.1f}" y="{height - bottom + 18}" text-anchor="middle" '
            f'fill="#59636e">¥{tick:.3f}</text>'
        )
        tick += step
    parts.append(
        f'<text x="{(left + width - right) / 2}" y="{height - 10}" text-anchor="middle" '
        'fill="#59636e">每题生成费用（元）</text>'
    )
    ordered = sorted(rows.items(), key=lambda item: item[1]["cost"])
    for _, row in ordered:
        cx, cy = x(row["cost"]), y(row["rate"])
        parts.append(
            f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{y(row["ci_low"]):.1f}" '
            f'y2="{y(row["ci_high"]):.1f}" stroke="#2a78d6" stroke-width="2" opacity="0.35"/>'
        )
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="#2a78d6" stroke="#fff" stroke-width="2"/>'
        )
    for i, (label, row) in enumerate(ordered):
        # Close neighbours alternate above and below their mark; the halo keeps text readable.
        cx, cy = x(row["cost"]), y(row["rate"])
        ty = cy + 20 if i % 2 == 0 else cy - 12
        parts.append(
            f'<text x="{cx + 6:.1f}" y="{ty:.1f}" fill="#1f2328" paint-order="stroke" '
            f'stroke="#fff" stroke-width="4">{names[label]} {row["rate"]:.1%}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def by_kind(arms, kinds, keys, names, prices):
    """Regression turns by the rule's kind: why the expensive path is kept for some questions."""
    lines = ["| 题的类型（规则判定） | 轮数 | " + " | ".join(names.values()) + " |"]
    lines.append("|---|---|" + "---|" * len(names))
    for kind, label in (("lookup", "单点查询"), ("matrix", "跨公司或跨期"), ("open", "链式追问")):
        group = [k for k in keys if kinds[k] == kind]
        if not group:
            continue
        cells = [f"{figures(arms[a], group, prices)['rate']:.1%}" for a in names]
        lines.append(f"| {label} | {len(group)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build(options):
    arms = read_runs(options.runs)
    candidates = json.loads(Path(options.candidates).read_text(encoding="utf-8"))
    text = {(c["id"], t["id"]): t["question"] for c in candidates["cases"] for t in c["turns"]}
    tuned = set(json.loads(Path(options.tuned).read_text(encoding="utf-8")))
    labels = [item.split("=", 1) for item in options.arm]
    names = {key: value for key, value in labels}
    rounds = {key: merged_rounds(arms[key], options.review) for key in names}
    base = rounds[options.fixed][0]
    keys = sorted(set.intersection(*(set(r) for rs in rounds.values() for r in rs)))
    companies = options.companies.split(",")
    kinds = {
        key: route(text[key], [name for name in companies if name in text[key]]) for key in keys
    }
    rounds["routed"] = replayed(rounds[options.fixed], rounds[options.agent], kinds)
    names_all = dict(names, routed="分流（auto）")
    source = {key: "实跑三轮" for key in names}
    source["routed"] = "回放（逐题取对应一臂的实跑结果）"
    scopes = (
        (
            "未调参加留出（对外口径）",
            [k for k in keys if k[0] not in tuned or base[k]["split"] != "regression"],
        ),
        ("全部（含试跑调参用过的题）", keys),
    )
    sections, charts, summary = [], {}, {}
    for title, group in scopes:
        rows = {key: figures(rounds[key], group, PRICES) for key in names_all}
        sections.append(f"### {title}，{len(group)} 轮\n\n{table(rows, names_all, source)}")
        comparisons = []
        for key in names_all:
            if key != options.fixed:
                pair = paired(rounds[options.fixed], rounds[key], group)
                comparisons.append(
                    f"- 固定流程 → {names_all[key]}：{pair['better']} 题变好、{pair['worse']} 题变差，"
                    f"符号检验 p={pair['p']:.2f}"
                )
        sections.append("逐题配对（各题三轮平均）：\n\n" + "\n".join(comparisons))
        charts[title], summary[title] = rows, rows
    routed_fixed = sum(kinds[k] == "lookup" for k in scopes[0][1])
    regression = [k for k in keys if base[k]["split"] == "regression"]
    regression_untuned = [k for k in regression if k[0] not in tuned]
    head = scopes[0][0]
    text_out = "\n\n".join(
        [
            MARK_BEGIN,
            "## 质量与成本权衡（#118）",
            *([options.conclusion] if options.conclusion else []),
            "每个数字都来自已判分的运行，没有新跑模型。“实跑”是该配置自己的三轮；“回放”是按路由规则"
            "逐题取固定流程或新 Agent 那一轮的结果，没有真实跑过 auto，不含路由本身的开销。费用只算"
            "生成，按 ¥1/百万输入、¥2/百万输出 token 估算，不含评委与本机检索。“前沿”只看点估计；"
            "配置之间通过率的差都小于题量能检出的幅度，见下面的配对结果。",
            *sections,
            f"分流把未调参加留出的 {len(scopes[0][1])} 轮里的 {routed_fixed} 轮送固定流程。",
            f"### 分题型（只看回归集未调参的 {len(regression_untuned)} 轮，留出集不拆）",
            by_kind(rounds, kinds, regression_untuned, names_all, PRICES),
            MARK_END,
        ]
    )
    Path(options.output).write_text(text_out + "\n", encoding="utf-8")
    Path(options.chart).write_text(
        chart(summary[head], names_all, "每题生成费用与可核对通过率（未调参加留出）") + "\n",
        encoding="utf-8",
    )
    return text_out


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
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--tuned", type=Path, required=True, help="JSON list of tuned case ids")
    parser.add_argument("--review", default="cloud-review-terra-v4.json")
    parser.add_argument("--arm", action="append", required=True, metavar="LABEL=NAME")
    parser.add_argument("--fixed", default="fixed-base")
    parser.add_argument("--agent", default="agent-new")
    parser.add_argument(
        "--companies", required=True, help="the library's company names, comma-separated"
    )
    parser.add_argument("--conclusion", help="the one-sentence reading of the table")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chart", type=Path, required=True)
    parser.add_argument("--insert-into", type=Path, nargs="*", default=[])
    options = parser.parse_args()
    section = build(options)
    for path in options.insert_into:
        insert_section(path, section)
    print(section)
    return 0


if __name__ == "__main__":
    sys.exit(main())
