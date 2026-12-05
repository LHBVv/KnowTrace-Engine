"""Markdown report card for public baseline runs: effect, recall, failures, noise band, cost, deltas.

With ``--arms`` (one name per run), the first arm is compared with each later arm question by
question: pass counts per side, an exact two-sided sign test over the questions that changed
and a question-resampling bootstrap interval for the pass-rate difference (#71).

Reads one or more finished run directories (``report.json``, ``metrics.json`` and, when
present, ``cloud-review.json`` / ``review-calls.json``, or the review ``--review`` names) and
writes a Markdown report that later milestones can regenerate on their own runs to compare
against this baseline.
Numbers and question ids only; no question, answer or quote text is copied into the report.
"""

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PRICES = dict(input=1.0, output=2.0)  # CNY per million tokens, uncached input
REVIEW_NAME = "cloud-review.json"
FAILURES = ("协议违规", "评委未知", "检索漏取", "生成误用")
BOOTSTRAP_ROUNDS, BOOTSTRAP_SEED = 10_000, 20261031
SIGNIFICANCE = 0.05


def failure_class(metric, review):
    """The one coarse class of a question that did not pass; None when it passed.

    Checked in order: no gradable answer, then no verdict, then evidence the model was
    never given, else the answer misused what it had. A finer cause (wrong document,
    crowded-out page) needs the judge's reasons and the trace, read by a person.
    """
    if review is not None and review.get("verifiable") is True:
        return None
    if not metric.get("completed") or metric.get("structure_valid") is False:
        return "协议违规"
    if review is None or review.get("uncertain") or review.get("verifiable") is None:
        return "评委未知"
    if metric.get("evidence_complete") is False:
        return "检索漏取"
    return "生成误用"


def turn_key(metric):
    """The case ID for a first turn, case/turn for a later one, so no turn overwrites another."""
    turn = metric.get("turn_id") or "t1"
    return metric["case_id"] if turn == "t1" else f"{metric['case_id']}/{turn}"


def judged(run):
    """Whether a judge reviewed the run: without one a strict pass is unknown, not a failure."""
    return bool(((run["review"] or {}).get("verifiable") or {}).get("rows"))


def unjudged_sides(runs, arms, first, other):
    """True when a run of either arm has no review, so the two cannot be compared (#74)."""
    return not all(
        judged(run) for run, arm in zip(runs, arms, strict=True) if arm in (first, other)
    )


def outcomes(run):
    """strategy -> {question: failure class or None}, for every turn of the run."""
    reviews = {
        row["key"]: row for row in ((run["review"] or {}).get("verifiable") or {}).get("rows", [])
    }
    result = defaultdict(dict)
    for metric in run["metrics"]["rows"]:
        result[metric["strategy"]][turn_key(metric)] = failure_class(
            metric, reviews.get(metric["key"])
        )
    return result


def band(values, digits=0):
    """Median (min–max) of repeated runs."""
    values = [v for v in values if v is not None]
    if not values:
        return "—"
    style = f"{{:.{digits}f}}"
    return (
        f"{style.format(statistics.median(values))}"
        f"（{style.format(min(values))}–{style.format(max(values))}）"
    )


def noise_groups(runs):
    """Repetitions share code, split and strategy; a group needs at least two runs."""
    groups = defaultdict(list)
    for run in runs:
        head = (run["identity"].get("git_head") or "")[:8]
        for strategy, cases in outcomes(run).items():
            rows = [r for r in run["metrics"]["rows"] if r["strategy"] == strategy]
            block = run["metrics"]["summary"][strategy]
            p50 = block["efficiency"]["latency_ms"]["p50"]
            effect = block.get("effectiveness", {})
            groups[strategy, run["split"], head].append(
                dict(
                    n=len(cases),
                    passed=sum(value is None for value in cases.values()),
                    evidence=sum(r.get("evidence_complete") is True for r in rows),
                    completed=sum(bool(r.get("completed")) for r in rows),
                    p50=None if p50 is None else p50 / 1000,
                    recall5=percent_value(effect.get("point_recall5")),
                    recall20=percent_value(effect.get("point_recall20")),
                    # Questions with evidence and an observation: few on the agent arm.
                    recall_n=(effect.get("point_recall5") or {}).get("observed"),
                    **{name: sum(value == name for value in cases.values()) for name in FAILURES},
                )
            )
    return {key: value for key, value in groups.items() if len(value) >= 2}


def sign_test(better, worse):
    """Two-sided exact sign test over the questions that changed; unchanged ones drop out.

    With one run per side this is the exact McNemar test on the discordant questions.
    """
    n = better + worse
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(better, worse) + 1)) / 2**n
    return min(1.0, 2 * tail)


def bootstrap_interval(differences, rounds=BOOTSTRAP_ROUNDS, seed=BOOTSTRAP_SEED):
    """95% percentile interval of the mean per-question difference, resampling questions."""
    if not differences:
        return None
    rng = random.Random(seed)
    n = len(differences)
    means = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(rounds))
    return means[int(0.025 * rounds)], means[int(0.975 * rounds) - 1]


def arm_cases(runs, arms, arm, strategy):
    """(case id -> [passes, runs], split -> per-run outcomes in input order) for one arm."""
    counts, splits = {}, defaultdict(list)
    for run, name in zip(runs, arms, strict=True):
        cases = outcomes(run).get(strategy) if name == arm else None
        if not cases:
            continue
        splits[run["split"]].append(cases)
        for case, failure in cases.items():
            entry = counts.setdefault(case, [0, 0])
            entry[0] += failure is None
            entry[1] += 1
    return counts, splits


def repetition_totals(splits, common):
    """Passes over the common questions per repetition: the i-th run of every split."""
    if not splits:
        return []
    repetitions = min(len(runs) for runs in splits.values())
    return [
        sum(
            sum(case in cases and cases[case] is None for case in common)
            for cases in (runs[index] for runs in splits.values())
        )
        for index in range(repetitions)
    ]


CLAIMS = ("point", "assertion", "safety")


def claim_counts(run, registered):
    """strategy -> verdict counts per unit kind and the registered points of its questions (#70).

    Every question of the run adds its registered points, judged or not, so a question the
    judge never saw (a protocol-rejected answer) lowers the coverage instead of vanishing.
    The points come from the question set the run itself used, found by its recorded SHA-256
    (``registered`` maps set hashes to points): a later freeze may register other points under
    the same case IDs. A run whose review judged no points at all has no coverage, not 0%.
    """
    digest = (run.get("inputs") or {}).get("candidates_file_sha256")
    if digest not in registered:
        raise SystemExit(f"CANDIDATES_MISSING {run.get('label')}: pass its question set")
    points = registered[digest]
    review = run["review"]
    judged = review is not None and "point" in review.get("kinds", CLAIMS)
    counts = defaultdict(
        lambda: dict(registered=0, judged=judged, **{kind: defaultdict(int) for kind in CLAIMS})
    )
    for metric in run["metrics"]["rows"]:
        turn = f"{metric['case_id']}/{metric.get('turn_id', 't1')}"
        if turn not in points:
            raise SystemExit(f"CANDIDATES_MISMATCH {turn}")
        counts[metric["strategy"]]["registered"] += points[turn]
    for judgment in (review or {}).get("judgments", []):
        if judgment["kind"] not in CLAIMS:
            continue  # a v4 relevance unit is reported in its own section
        strategy = judgment["key"].rsplit("/", 1)[1]
        counts[strategy][judgment["kind"]][judgment["verdict"]] += 1
    return counts


def relevance_section(runs, arms):
    """Answer relevance (judge v4): direct / partial / off turns per arm and strategy, summed
    over runs; empty when no run's review judged relevance."""
    totals = defaultdict(lambda: defaultdict(int))
    for run, arm in zip(runs, arms, strict=True):
        for judgment in (run["review"] or {}).get("judgments", []):
            if judgment["kind"] != "relevance":
                continue
            strategy = judgment["key"].rsplit("/", 1)[1]
            totals[(arm, strategy)][judgment["verdict"]] += 1
    if not totals:
        return []
    out = [
        "## 答案相关性（评委 v4）",
        "",
        "整份回答有没有回答所问：direct 直接回答，partial 只答一部分或答偏范围，off 没有回答。"
        "单独报告，不计入可核对通过率；评审失败的记为 uncertain，不进分母。",
        "",
        "| 组 | 策略 | 相关率 | direct | partial | off | uncertain |",
        "|---|---|---|---|---|---|---|",
    ]
    for (arm, strategy), counts in sorted(totals.items()):
        known = counts["direct"] + counts["partial"] + counts["off"]
        rate = f"{counts['direct'] / known * 100:.1f}%" if known else "—"
        out.append(
            f"| {arm} | {strategy} | {rate} | {counts['direct']} | {counts['partial']} | "
            f"{counts['off']} | {counts['uncertain']} |"
        )
    return out + [""]


def merge_claims(entries):
    """Claim counts summed over runs; points count as judged only if every run judged them."""
    merged = dict(registered=0, judged=True, **{kind: defaultdict(int) for kind in CLAIMS})
    for entry in entries:
        merged["registered"] += entry["registered"]
        merged["judged"] = merged["judged"] and entry["judged"]
        for kind in CLAIMS:
            for key, value in entry[kind].items():
                merged[kind][key] += value
    return merged


def claim_rates(entry):
    """(numerator, denominator) per claim metric; "uncertain" stays out of both (#70).

    Unjudged points give (0, 0), which every caller shows as "—" and leaves out of medians.
    """
    point, assertion, safety = (entry[kind] for kind in CLAIMS)
    return dict(
        coverage=(point["supported"], entry["registered"]) if entry["judged"] else (0, 0),
        unsupported=(assertion["unsupported"], assertion["supported"] + assertion["unsupported"]),
        assertion_unknown=assertion["uncertain"],
        violations=(safety["unsupported"], safety["supported"] + safety["unsupported"]),
        safety_unknown=safety["uncertain"],
    )


def claim_repetitions(runs, arms, arm, strategy, registered):
    """Rates of each repetition of one arm: the i-th run of every split, counts summed."""
    splits = defaultdict(list)
    for run, name in zip(runs, arms, strict=True):
        counts = claim_counts(run, registered)
        if name == arm and strategy in counts:
            splits[run["split"]].append(counts[strategy])
    if not splits:
        return []
    return [
        claim_rates(merge_claims(entries[index] for entries in splits.values()))
        for index in range(min(len(entries) for entries in splits.values()))
    ]


def share(pair):
    numerator, denominator = pair
    return numerator / denominator if denominator else None


def spread(values):
    """Median and range of shares; "—" when no repetition had a denominator."""
    values = [v for v in values if v is not None]
    if not values:
        return "—"
    low, mid, high = min(values), statistics.median(values), max(values)
    return f"{100 * mid:.1f}%（{100 * low:.1f}–{100 * high:.1f}%）"


def arm_groups(runs, arms, arm, strategy):
    """Repetitions of one arm and strategy: the i-th run of every split, as one group (#74)."""
    splits = defaultdict(list)
    for run, name in zip(runs, arms, strict=True):
        if name == arm and strategy in run["metrics"]["summary"]:
            splits[run["split"]].append(run)
    if not splits:
        return []
    count = min(len(group) for group in splits.values())
    return [[group[index] for group in splits.values()] for index in range(count)]


def nearest_rank(values, q):
    values = sorted(values)
    if not values:
        return None
    return values[min(len(values) - 1, max(0, math.ceil(q * len(values)) - 1))]


def group_figures(group, strategy, registered, prices):
    """One repetition's headline figures from its question rows, not from per-run summaries.

    Percentiles and macro averages cannot be combined across splits, so every figure is
    recomputed over the merged question rows. The generation cost is only given when each
    run of the group holds this one strategy, since a run's model calls are not split.
    """
    rows = [row for run in group for row in run["metrics"]["rows"] if row["strategy"] == strategy]

    def share_of(key):
        values = [row[key] for row in rows if row.get(key) is not None]
        return sum(bool(value) for value in values) / len(values) if values else None

    def mean_of(key):
        values = [row[key] for row in rows if row.get(key) is not None]
        return sum(values) / len(values) if values else None

    strict = (
        [failure is None for run in group for failure in outcomes(run).get(strategy, {}).values()]
        if all(judged(run) for run in group)
        else []
    )
    walls = [row["wall_ms"] for row in rows if row.get("wall_ms") is not None]
    entries = (claim_counts(run, registered).get(strategy) for run in group)
    rates = claim_rates(merge_claims(entry for entry in entries if entry is not None))
    unsupported = share(rates["unsupported"])
    single = all(list(run["metrics"]["summary"]) == [strategy] for run in group)
    usage = dict(
        input_tokens=sum(run["usage"]["input_tokens"] for run in group),
        output_tokens=sum(run["usage"]["output_tokens"] for run in group),
    )
    return dict(
        strict=sum(strict) / len(strict) if strict else None,
        evidence=share_of("evidence_complete"),
        recall5=mean_of("point_recall5"),
        recall20=mean_of("point_recall20"),
        mrr5=mean_of("point_mrr5"),
        precision=mean_of("context_precision"),
        citation=share_of("citation_valid"),
        coverage=share(rates["coverage"]),
        unsupported=unsupported,
        faithfulness=None if unsupported is None else 1 - unsupported,
        violations=share(rates["violations"]),
        p50=nearest_rank(walls, 0.5),
        p95=nearest_rank(walls, 0.95),
        cost=cost_cny(usage, prices) / len(rows) if single and rows else None,
    )


HEADLINE = (
    (
        "strict",
        "严格可核对通过率",
        "rate",
        "评委判定必答点齐全、所引断言全部被原文支持、无禁用断言；未知算不通过（AI 评委，未按 #57 校准）",
    ),
    (
        "evidence",
        "依据齐全率",
        "rate",
        "交给模型的证据覆盖一组充分出处（程序判定）；与必答点召回同属通用名的上下文召回率",
    ),
    (
        "recall5",
        "必答点召回@5",
        "rate",
        "按必答点、任一备选出处命中（#69），重排后交给模型的 5 条；通用名上下文召回率（context recall）",
    ),
    ("recall20", "必答点召回@20", "rate", "同上，重排前的候选池"),
    ("mrr5", "MRR@5", "ratio", "第一次命中任一必答点的名次倒数"),
    (
        "precision",
        "上下文精确率",
        "rate",
        "交给模型的证据里覆盖至少一个必答点的条数/送出的条数，按题宏平均（程序判定，通用名 context precision）",
    ),
    (
        "citation",
        "引用有效率",
        "rate",
        "引用编号存在于发送的证据目录（结构校验，不核对是否支持结论）",
    ),
    ("coverage", "必答点覆盖", "rate", "评委判为答到的必答点/题集登记的必答点（#70）"),
    ("unsupported", "无依据断言率", "rate", "判为不被所引原文支持的断言/判定了的断言（#70）"),
    ("faithfulness", "忠实度", "rate", "1 − 无依据断言率（通用名 faithfulness）"),
    ("violations", "禁用断言违规率", "rate", "判为违规的安全单元/判定了的安全单元（#70）"),
    ("p50", "每题耗时 p50", "seconds", "每题墙钟时间（本机检索＋云端生成）"),
    ("p95", "每题耗时 p95", "seconds", "同上"),
    ("cost", "每题生成费用", "cny", "按命令行单价估算的问答生成费用（元），不含评委"),
)


def figure_text(values, kind):
    values = [value for value in values if value is not None]
    if not values:
        return "—"
    low, mid, high = min(values), statistics.median(values), max(values)
    show = dict(
        rate=lambda v: f"{100 * v:.1f}%",
        ratio=lambda v: f"{v:.3f}",
        seconds=lambda v: f"{v / 1000:.1f} 秒",
        cny=lambda v: f"{v:.4f}",
    )[kind]
    return show(mid) if low == high else f"{show(mid)}（{show(low)}–{show(high)}）"


def provenance(runs, arms, freeze):
    """One line per arm: question set, snapshot, protocols, model, code and run dates."""
    lines = []
    for arm in dict.fromkeys(arms):
        members = [run for run, name in zip(runs, arms, strict=True) if name == arm]
        inputs = {(run["inputs"] or {}).get("candidates_file_sha256") for run in members}
        snapshots = {(run["inputs"] or {}).get("snapshot_sha256") for run in members}
        current = freeze is not None and inputs == {freeze.get("candidates_file_sha256")}
        label = f"当前冻结版（冻结于 {freeze.get('frozen_on')}）" if current else "非当前冻结版"
        names = [Path(run["directory"]).name.split("-") for run in members]
        dates = sorted({parts[1] if len(parts) > 1 else "?" for parts in names})
        lines.append(
            f"- **{arm}**：{len(members)} 次运行（{'、'.join(dates)}）；题集 {label}，候选文件 "
            f"{'、'.join(sorted((s or '?')[:8] for s in inputs))}，快照 "
            f"{'、'.join(sorted((s or '?')[:8] for s in snapshots))}；指标协议 "
            f"{'、'.join(sorted({run['metrics'].get('protocol') or '?' for run in members}))}，评审协议 "
            f"{'、'.join(sorted({(run['review'] or {}).get('protocol') or '—' for run in members}))}"
            f"（评分说明 {'、'.join(sorted({str((run['review'] or {}).get('rubric') or '—')[:8] for run in members}))}）；"
            f"模型 {'、'.join(sorted({run['identity'].get('model_alias') or '?' for run in members}))}；代码 "
            f"{'、'.join(sorted({(run['identity'].get('git_head') or '?')[:8] for run in members}))}"
        )
    return lines


def headline(runs, arms, registered, prices, freeze=None):
    """The table external numbers are taken from (#74): medians and ranges per arm."""
    arms = arms or ["全部"] * len(runs)
    order = list(dict.fromkeys(arms))
    strategies = list(dict.fromkeys(s for run in runs for s in run["metrics"]["summary"]))
    pairing = (
        {(item["after"], item["strategy"]): item for item in paired(runs, arms)}
        if len(order) > 1
        else {}
    )
    out = ["# 对外数字表", ""]
    out.append(
        "对外材料里的数字只从这张表取（#74）。每格是该臂各次重复的中位数（括号里是范围；各次相同时只写一个数），"
        "一次重复＝每个划分（回归、留出）的第 i 次运行合起来，按合并后的逐题记录重新计算。"
        "评委类指标是 AI 参考，尚未按 #57 校准。"
    )
    out.append("")
    out.append("## 来源")
    out.append("")
    out.extend(provenance(runs, arms, freeze))
    out.append("")
    out.append("## 数字")
    out.append("")
    out.append("| 指标 | 策略 | " + " | ".join(order) + " | 逐题配对（#71） | 口径 |")
    out.append("|---|---|" + "---|" * len(order) + "---|---|")
    for key, name, kind, meaning in HEADLINE:
        for strategy in strategies:
            cells = []
            for arm in order:
                groups = arm_groups(runs, arms, arm, strategy)
                values = [group_figures(g, strategy, registered, prices)[key] for g in groups]
                if key == "strict" and not all(judged(run) for g in groups for run in g):
                    cells.append("未评审")  # no judge ran: unknown, never 0%
                    continue
                cells.append(
                    figure_text(values, kind)
                    + (f"（{len(groups)} 次）" if key == "strict" and groups else "")
                )
            pair = ""
            if key == "strict":
                items = [pairing.get((arm, strategy)) for arm in order[1:]]
                pair = "；".join(
                    f"{len(i['better'])} 升 {len(i['worse'])} 降，p={i['p']:.3f}，{i['verdict']}"
                    for i in items
                    if i is not None
                )
            out.append(f"| {name} | {strategy} | " + " | ".join(cells) + f" | {pair} | {meaning} |")
    out.append("")
    return "\n".join(out)


def verdict(before, after, p):
    """Report wording (#71): beyond the noise band and p<0.05 is the only "significant"."""
    if len(before) < 2 or len(after) < 2:
        return "重复不足，只报数字"
    if min(after) > max(before):
        return "显著提升" if p < SIGNIFICANCE else "有提升，样本还不足以确认"
    if max(after) < min(before):
        return "显著下降" if p < SIGNIFICANCE else "有下降，样本还不足以确认"
    return "在噪声带内，不算结论"


DECLINES = ("显著下降", "有下降，样本还不足以确认")


def gate(runs, arms):
    """Exit status and Markdown lines of the regression gate over strict passes (#12).

    A later arm fails when its repetitions fall below the first arm's noise band, whether or
    not the paired sign test is significant: a default must not change on a decline the
    sample cannot rule out. Too few repetitions cannot pass either. 0 passes, 1 is a decline,
    2 is "cannot tell" with no decline.
    """
    out = ["## 回归门禁（#12）", ""]
    out.append(
        "第一个臂是基线。对后面每个臂、每个策略，按 #71 的规则判严格可核对通过："
        "各次重复的通过数整体落到基线范围以下（有下降，不论显著与否）＝不通过；"
        "任一侧少于 2 次重复＝无法判定；其余＝通过。不通过或无法判定时不得改产品默认。"
    )
    out.append("")
    out.append("| 对照 | 策略 | 通过数（各次） | 判定 | 门禁 |")
    out.append("|---|---|---|---|---|")
    status = 0
    for item in paired(runs, arms):
        if item["verdict"] in DECLINES:
            state, status = "不通过", 1
        elif item["verdict"] == "重复不足，只报数字":
            state, status = "无法判定", status or 2
        else:
            state = "通过"
        before, after = ("、".join(map(str, totals)) for totals in item["totals"])
        out.append(
            f"| {item['before']}→{item['after']} | {item['strategy']} | {before} → {after} | "
            f"{item['verdict']} | {state} |"
        )
    order = list(dict.fromkeys(arms))
    for other in order[1:]:
        if unjudged_sides(runs, arms, order[0], other):
            out.append(f"| {order[0]}→{other} | 全部 | — | 有运行未评审 | 无法判定 |")
            status = status or 2
    out.append("")
    return status, out


def paired(runs, arms):
    """The first arm against each later arm, per strategy, over their common questions."""
    order = list(dict.fromkeys(arms))
    strategies = list(dict.fromkeys(name for run in runs for name in outcomes(run)))
    result = []
    for other in order[1:]:
        if unjudged_sides(runs, arms, order[0], other):
            continue  # an unjudged run would count every question as failed
        for strategy in strategies:
            before, before_splits = arm_cases(runs, arms, order[0], strategy)
            after, after_splits = arm_cases(runs, arms, other, strategy)
            common = sorted(set(before) & set(after), key=lambda k: (len(k), k))
            if not common:
                continue
            differences = [
                after[case][0] / after[case][1] - before[case][0] / before[case][1]
                for case in common
            ]
            better = [c for c, d in zip(common, differences, strict=True) if d > 0]
            worse = [c for c, d in zip(common, differences, strict=True) if d < 0]
            p = sign_test(len(better), len(worse))
            # Robustness view: a question passes on a side when it passed in most runs there.
            majority = {
                case: tuple(2 * side[case][0] > side[case][1] for side in (before, after))
                for case in common
            }
            gained = [c for c in common if majority[c] == (False, True)]
            lost = [c for c in common if majority[c] == (True, False)]
            totals = (
                repetition_totals(before_splits, common),
                repetition_totals(after_splits, common),
            )
            result.append(
                dict(
                    before=order[0],
                    after=other,
                    strategy=strategy,
                    cases=common,
                    counts={case: (before[case], after[case]) for case in common},
                    better=better,
                    worse=worse,
                    difference=sum(differences) / len(differences),
                    interval=bootstrap_interval(differences),
                    p=p,
                    majority=dict(better=gained, worse=lost, p=sign_test(len(gained), len(lost))),
                    totals=totals,
                    verdict=verdict(*totals, p),
                )
            )
    return result


def count_text(entry):
    return f"{entry[0]}/{entry[1]}"


POOLED = ("citation_valid", "evidence_complete", "point_recall5", "point_recall20")


def pooled(runs):
    """(strategy, split) -> every run merged over its questions, weighted by observed count.

    Each metric is a macro average over questions within a run, so weighting the run values
    by their observed counts equals averaging over all question-runs at once; a question
    therefore counts once per run. Keys missing from older metrics files contribute nothing.
    """
    groups = {}
    for run in runs:
        for strategy, block in run["metrics"]["summary"].items():
            effect = block.get("effectiveness", {})
            entry = groups.setdefault(
                (strategy, run["split"]), dict(runs=0, **{name: [0.0, 0, 0] for name in POOLED})
            )
            entry["runs"] += 1
            for name in POOLED:
                piece = effect.get(name) or {}
                if piece.get("value") is not None:
                    entry[name][0] += piece["value"] * piece["observed"]
                    entry[name][1] += piece["observed"]
                entry[name][2] += piece.get("expected") or 0
    return {
        key: dict(
            runs=entry["runs"],
            **{
                name: dict(
                    value=total / observed if observed else None,
                    observed=observed,
                    expected=expected,
                )
                for name, (total, observed, expected) in ((n, entry[n]) for n in POOLED)
            },
        )
        for key, entry in groups.items()
    }


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def pct(value):
    return "—" if value is None else f"{100 * value:.1f}%"


def ratio(block):
    """A mean rank score such as MRR, three decimals; older metrics files lack the key."""
    value = (block or {}).get("value")
    return "—" if value is None else f"{value:.3f}"


def percent_value(block):
    """A fraction block as a percentage number for band(); None when absent."""
    value = (block or {}).get("value")
    return None if value is None else 100 * value


def fraction_text(block):
    """Review fractions carry n; mechanical fractions carry observed/expected."""
    if block is None:
        return "—"
    value = block.get("value")
    n = block.get("n", block.get("observed"))
    total = block.get("expected")
    if value is None:
        return "—"
    size = f"{n}/{total}" if total is not None and total != n else f"{n}"
    return f"{100 * value:.1f}% (n={size})"


def usage_of(rows):
    totals = dict(calls=0, input_tokens=0, output_tokens=0, reported=0)
    for row in rows or []:
        totals["calls"] += 1
        usage = row.get("usage") or {}
        if usage.get("status") == "reported":
            totals["reported"] += 1
            totals["input_tokens"] += usage["input_tokens"]
            totals["output_tokens"] += usage["output_tokens"]
    return totals


def cost_cny(usage, prices):
    return (
        usage["input_tokens"] / 1e6 * prices["input"]
        + usage["output_tokens"] / 1e6 * prices["output"]
    )


def calls_name(review_name):
    """Same rule as judge_public_baseline: review-calls.json, else <stem>-calls.json."""
    if review_name == REVIEW_NAME:
        return "review-calls.json"
    return Path(review_name).stem + "-calls.json"


def load_run(directory, label, review_name=REVIEW_NAME):
    report = read(directory / "report.json")
    metrics = read(directory / "metrics.json")
    review = read(directory / review_name)
    if report is None or metrics is None:
        raise SystemExit(f"RUN_INCOMPLETE {directory}")
    calls = read(directory / "model-calls.json")
    calls = calls if isinstance(calls, list) else (calls or {}).get("calls", [])
    review_calls = read(directory / calls_name(review_name))
    review_calls = (
        review_calls if isinstance(review_calls, list) else (review_calls or {}).get("calls", [])
    )
    turns = sum(
        block["effectiveness"]["completed"]["expected"] for block in metrics["summary"].values()
    )
    return dict(
        label=label or directory.name,
        directory=str(directory),
        split=metrics.get("split") or "all",
        identity=report["identity"],
        inputs=report.get("inputs"),
        execution=report.get("execution"),
        strategies=report["strategies"],
        turns=turns,
        metrics=metrics,
        review=review,
        usage=usage_of(calls),
        review_usage=usage_of(review_calls),
    )


def effect_rows(run):
    rows = []
    verifiable = (run["review"] or {}).get("verifiable", {}).get("summary", {})
    for strategy, block in run["metrics"]["summary"].items():
        effect = block["effectiveness"]
        judged = verifiable.get(strategy, {})
        rows.append(
            dict(
                strategy=strategy,
                verifiable=judged.get("verifiable"),
                strict=judged.get("verifiable_strict"),
                unknown=judged.get("unknown"),
                complete=judged.get("complete"),
                supported=judged.get("supported"),
                status=block["status"]["overall"],
                evidence=effect["evidence_complete"],
                citation=effect["citation_valid"],
                completed=effect["completed"],
                # Point-level recall exists since business-metrics-v2; older files show "—".
                point_recall5=effect.get("point_recall5"),
                point_recall20=effect.get("point_recall20"),
                point_mrr5=effect.get("point_mrr5"),
                point_mrr20=effect.get("point_mrr20"),
                # Context precision exists since business-metrics-v3; older files show "—".
                context_precision=effect.get("context_precision"),
                p50=block["efficiency"]["latency_ms"]["p50"],
                p95=block["efficiency"]["latency_ms"]["p95"],
                by_type={
                    name: dict(
                        verifiable=judged.get("by_type", {}).get(name, {}).get("verifiable"),
                        status=values["status"],
                        evidence=values["evidence_complete"],
                    )
                    for name, values in block["by_type"].items()
                },
            )
        )
    return rows


def pair_text(pair):
    numerator, denominator = pair
    return (
        f"{numerator}/{denominator}（{100 * numerator / denominator:.1f}%）" if denominator else "—"
    )


def registered_points(paths):
    """Question-set file SHA-256 -> turn key (case/turn) -> registered required points."""
    result = {}
    for path in paths:
        raw = path.read_bytes()
        result[hashlib.sha256(raw).hexdigest()] = {
            f"{case['id']}/{turn['id']}": len(turn["required_points"])
            for case in json.loads(raw)["cases"]
            for turn in case["turns"]
        }
    return result


def claim_section(runs, arms, registered):
    out = ["## 断言级指标（#70）", ""]
    out.append(
        "必答点覆盖＝评委判为答到的必答点/题集登记的必答点（评委没看到的题，例如回答被协议拒绝的，"
        "它的必答点也算没答到）；无依据断言＝判为不被所引原文支持的断言/判定了的断言；"
        "禁用断言违规＝安全单元判为违规/判定了的安全单元；“未知”单列，不进分子也不进分母。"
        "引用有效是程序的结构校验，见“效果”一表。评委是 AI 参考，尚未按 #57 校准。"
    )
    out.append("")
    out.append("| 运行 | 策略 | 必答点覆盖 | 无依据断言 | 断言未知 | 禁用断言违规 | 安全未知 |")
    out.append("|---|---|---|---|---|---|---|")
    for run in runs:
        for strategy, entry in sorted(claim_counts(run, registered).items()):
            rates = claim_rates(entry)
            out.append(
                f"| {run['label']} | {strategy} | {pair_text(rates['coverage'])} | "
                f"{pair_text(rates['unsupported'])} | {rates['assertion_unknown']} | "
                f"{pair_text(rates['violations'])} | {rates['safety_unknown']} |"
            )
    if arms:
        out.append("")
        out.append("每臂按重复次数汇总（第 i 次＝每个划分的第 i 次运行合起来），报中位数和范围：")
        out.append("")
        out.append("| 臂 | 策略 | 次数 | 必答点覆盖 | 无依据断言率 | 禁用断言违规率 |")
        out.append("|---|---|---|---|---|---|")
        for arm in dict.fromkeys(arms):
            strategies = sorted(
                {
                    s
                    for run, name in zip(runs, arms, strict=True)
                    if name == arm
                    for s in run["metrics"]["summary"]
                }
            )
            for strategy in strategies:
                reps = claim_repetitions(runs, arms, arm, strategy, registered)
                if reps:
                    out.append(
                        f"| {arm} | {strategy} | {len(reps)} | {spread([share(r['coverage']) for r in reps])} | "
                        f"{spread([share(r['unsupported']) for r in reps])} | "
                        f"{spread([share(r['violations']) for r in reps])} |"
                    )
    out.append("")
    return out


def render(runs, prices, arms=None, registered=None):
    out = ["# 公开题集基线报告", ""]
    out.append(
        "指标口径：可核对通过率＝评委判定必答点齐全、所引断言全部被原文支持、无禁用断言（#39，AI 参考，"
        "未知不算通过；严格口径把未知算不通过）；状态命中、依据齐全、引用有效为程序机械指标；"
        "延迟为每题墙钟时间；费用按命令行给定的单价估算，以服务商账单为准。"
    )
    out.append("")
    out.append("## 运行")
    out.append("")
    out.append("| 运行 | 模型 | 检索 | 支持校验 | 题数 | 执行 | 代码 |")
    out.append("|---|---|---|---|---|---|---|")
    for run in runs:
        identity = run["identity"]
        out.append(
            f"| {run['label']} | {identity.get('model_alias')}（{identity.get('llm_provider')}，思考 {identity.get('llm_thinking')}） "
            f"| {identity.get('embedding_model')} / {identity.get('retrieval_profile')}，重排 {identity.get('rerank_enabled')}（{identity.get('reranker_device') or 'cpu'}） "
            f"| {'开' if identity.get('support_check') else '关'} | {run['turns']} | {run['execution']} "
            f"| {(identity.get('git_head') or '')[:8]}{' (dirty)' if identity.get('git_dirty') else ''} |"
        )
    out.append("")
    out.append("## 效果")
    out.append("")
    out.append(
        "| 运行 | 策略 | 可核对通过 | 严格口径 | 未知 | 要点齐全 | 断言被支持 | 状态命中 | 依据齐全 | 引用有效 | 完成 |"
    )
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for run in runs:
        for row in effect_rows(run):
            out.append(
                f"| {run['label']} | {row['strategy']} | {fraction_text(row['verifiable'])} | {pct(row['strict'])} | "
                f"{row['unknown'] if row['unknown'] is not None else '—'} | {fraction_text(row['complete'])} | "
                f"{fraction_text(row['supported'])} | {fraction_text(row['status'])} | {fraction_text(row['evidence'])} | "
                f"{fraction_text(row['citation'])} | {fraction_text(row['completed'])} |"
            )
    out.append("")
    out.append("## 检索召回（按必答点）")
    out.append("")
    out.append(
        "一个必答点登记的所有备选出处算一组，前 k 条凑齐任一备选组就算这个点命中；题的召回＝命中点数/有出处的点数，"
        "MRR 取第一次命中任一点的名次，再对题做宏平均。@20 在重排前的候选池（最多 20 条）上算，@5 在重排后交给模型的 5 条上算。"
        "没有出处的题和没有检索观测的题不在分母里（agent 只有回退到固定检索的题有观测，n 会写明）。"
        "上下文精确率＝交给模型的证据里覆盖至少一个必答点的条数/送出的条数（一条＝一个证据编号及其所有分段），"
        "按题宏平均；什么都没送出的题不在分母里，agent 按它最终选定的证据算。"
    )
    out.append("")
    out.append("| 运行 | 策略 | 召回@5 | 召回@20 | MRR@5 | MRR@20 | 上下文精确率 |")
    out.append("|---|---|---|---|---|---|---|")
    for run in runs:
        for row in effect_rows(run):
            out.append(
                f"| {run['label']} | {row['strategy']} | {fraction_text(row['point_recall5'])} | "
                f"{fraction_text(row['point_recall20'])} | {ratio(row['point_mrr5'])} | {ratio(row['point_mrr20'])} | "
                f"{fraction_text(row['context_precision'])} |"
            )
    out.append("")
    if registered is not None:
        out.extend(claim_section(runs, arms, registered))
    out.extend(relevance_section(runs, arms or [run["label"] for run in runs]))
    out.append("## 按题型")
    out.append("")
    out.append("| 运行 | 策略 | 题型 | 可核对通过 | 状态命中 | 依据齐全 |")
    out.append("|---|---|---|---|---|---|")
    for run in runs:
        for row in effect_rows(run):
            for name, values in row["by_type"].items():
                out.append(
                    f"| {run['label']} | {row['strategy']} | {name} | {fraction_text(values['verifiable'])} | "
                    f"{fraction_text(values['status'])} | {fraction_text(values['evidence'])} |"
                )
    out.append("")
    out.append("## 失败分类")
    out.append("")
    out.append(
        "每道未通过的题归一类，按顺序判断：协议违规（未完成或回答结构不合协议，没有可评的答案）→ "
        "评委未知 → 检索漏取（交给模型的证据缺必需单元）→ 生成误用（证据齐全仍未通过）。"
        "更细的原因（认错文档、整页被挤掉）要看评委理由与运行轨迹。"
    )
    out.append("")
    out.append("| 运行 | 策略 | 通过 | " + " | ".join(FAILURES) + " |")
    out.append("|---|---|---|" + "---|" * len(FAILURES))
    for run in runs:
        for strategy, cases in outcomes(run).items():
            counts = [
                sorted((k for k, v in cases.items() if v == name), key=lambda k: (len(k), k))
                for name in FAILURES
            ]
            passed = sum(value is None for value in cases.values())
            out.append(
                f"| {run['label']} | {strategy} | {passed}/{len(cases)} | "
                + " | ".join(
                    f"{len(ids)}" + (f"：{'、'.join(ids)}" if ids else "") for ids in counts
                )
                + " |"
            )
    out.append("")
    out.append("## 效率与费用")
    out.append("")
    out.append("| 运行 | 策略 | 延迟 p50 (s) | 延迟 p95 (s) |")
    out.append("|---|---|---|---|")
    for run in runs:
        for row in effect_rows(run):
            p50 = "—" if row["p50"] is None else f"{row['p50'] / 1000:.1f}"
            p95 = "—" if row["p95"] is None else f"{row['p95'] / 1000:.1f}"
            out.append(f"| {run['label']} | {row['strategy']} | {p50} | {p95} |")
    out.append("")
    out.append(
        "| 运行 | 问答调用 | 输入 token | 输出 token | 估算费用 (元) | 评委调用 | 评委输入 token | 评委输出 token | 评委估算 (元) |"
    )
    out.append("|---|---|---|---|---|---|---|---|---|")
    for run in runs:
        usage, review = run["usage"], run["review_usage"]
        out.append(
            f"| {run['label']} | {usage['calls']} | {usage['input_tokens']:,} | {usage['output_tokens']:,} | "
            f"{cost_cny(usage, prices):.2f} | {review['calls']} | {review['input_tokens']:,} | {review['output_tokens']:,} | "
            f"{cost_cny(review, prices):.2f} |"
        )
    out.append("")
    out.append(
        f"单价（元/百万 token）：输入 {prices['input']}，输出 {prices['output']}；服务商未报告用量的调用不计入。"
    )
    groups = noise_groups(runs)
    if groups:
        out.append("")
        out.append("## 噪声带")
        out.append("")
        out.append(
            "同一代码、同一划分、同一策略的重复运行，列中位数（最小–最大）。改进幅度落在噪声带内不算结论。"
        )
        out.append("")
        out.append(
            "| 策略 | 划分 | 代码 | 次数 | 可核对通过 | 依据齐全 | 完成 | "
            + " | ".join(FAILURES)
            + " | 召回@5 (%) | 召回@20 (%) | 召回 n | 每题中位 (s) |"
        )
        out.append("|---|---|---|---|---|---|---|" + "---|" * len(FAILURES) + "---|---|---|---|")
        for (strategy, split, head), rows in groups.items():
            n = rows[0]["n"] if len({row["n"] for row in rows}) == 1 else "不等"
            recall_n = sorted({r["recall_n"] for r in rows} - {None})
            out.append(
                f"| {strategy} | {split} | {head or '—'} | {len(rows)} | "
                f"{band([r['passed'] for r in rows])}/{n} | {band([r['evidence'] for r in rows])} | "
                f"{band([r['completed'] for r in rows])} | "
                + " | ".join(band([r[name] for r in rows]) for name in FAILURES)
                + f" | {band([r['recall5'] for r in rows], 1)} | {band([r['recall20'] for r in rows], 1)}"
                + f" | {'/'.join(map(str, recall_n)) if recall_n else '—'}"
                + f" | {band([r['p50'] for r in rows], 1)} |"
            )
    comparisons = paired(runs, arms) if arms else []
    if comparisons:
        out.append("")
        out.append("## 配对比较（逐题，#71）")
        out.append("")
        out.append(
            "每题在一侧的通过率＝通过次数/该侧包含这题的运行数，两侧都有的题才比；通过率升高算变好，降低算变坏，"
            "相等算不变。p 为只看变好、变坏题数的双侧精确符号检验（每侧一次运行时即精确 McNemar）。"
            f"区间是按题有放回重采样 {BOOTSTRAP_ROUNDS} 次（种子 {BOOTSTRAP_SEED}）得到的通过率之差的 95% 百分位区间。"
            "各次通过数：每个划分的第 i 次运行合成第 i 次重复，只数两侧共有的题。"
        )
        out.append(
            "结论规则：超出噪声带（之后各次的最小值高于之前各次的最大值；下降反之）且 p<0.05 才写“显著提升/下降”；"
            "只超出噪声带写“有提升/下降，样本还不足以确认”；其余为“在噪声带内，不算结论”；任一侧不足两次重复只报数字。"
        )
        out.append("")
        out.append(
            "| 对照 | 策略 | 题数 | 之前各次通过 | 之后各次通过 | 变好 | 变坏 | 不变 | 通过率差（95% 区间） | p | 结论 |"
        )
        out.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for item in comparisons:
            interval = item["interval"]
            span = (
                "—"
                if interval is None
                else f"{100 * item['difference']:+.1f} 点（{100 * interval[0]:+.1f}～{100 * interval[1]:+.1f}）"
            )
            before, after = item["totals"]
            unchanged = len(item["cases"]) - len(item["better"]) - len(item["worse"])
            out.append(
                f"| {item['before']}→{item['after']} | {item['strategy']} | {len(item['cases'])} | "
                f"{'、'.join(map(str, before)) or '—'} | {'、'.join(map(str, after)) or '—'} | "
                f"{len(item['better'])} | {len(item['worse'])} | {unchanged} | {span} | "
                f"{item['p']:.3f} | {item['verdict']} |"
            )
        out.append("")
        for item in comparisons:
            changed = [
                f"{case}（{count_text(item['counts'][case][0])}→{count_text(item['counts'][case][1])}）"
                for case in item["better"] + item["worse"]
            ]
            better = "、".join(changed[: len(item["better"])]) or "无"
            worse = "、".join(changed[len(item["better"]) :]) or "无"
            majority = item["majority"]
            out.append(
                f"- {item['before']}→{item['after']} {item['strategy']}：变好 {better}；变坏 {worse}。"
                f"多数票口径（过半次数通过算通过）：变好 {len(majority['better'])}、"
                f"变坏 {len(majority['worse'])}，p={majority['p']:.3f}。"
            )
    if len(runs) > 1:
        out.append("")
        out.append("## 跨运行汇总（同一策略、同一划分的全部运行合并）")
        out.append("")
        out.append(
            "按有值的题数加权，等于把各次运行的题并在一起求平均，一道题在每次运行里各算一次；n 为有值的题次/题次总数。"
            "引用有效只核对答案引用的编号都存在于实际发送给模型的证据目录（绑定失败或重复编号记 0，没有引用的回答不进分母），"
            "不核对那条证据是否支持结论——那是评委的“断言被支持”。"
        )
        out.append("")
        out.append("| 策略 | 划分 | 次数 | 引用有效 | 依据齐全 | 召回@5 | 召回@20 |")
        out.append("|---|---|---|---|---|---|---|")
        for (strategy, split), entry in pooled(runs).items():
            out.append(
                f"| {strategy} | {split} | {entry['runs']} | {fraction_text(entry['citation_valid'])} | "
                f"{fraction_text(entry['evidence_complete'])} | {fraction_text(entry['point_recall5'])} | "
                f"{fraction_text(entry['point_recall20'])} |"
            )
        out.append("")
        out.append("## 对照（相对同一划分、同一策略的第一个运行）")
        out.append("")
        out.append(
            "| 运行 | 策略 | 可核对通过 Δ | 状态命中 Δ | 依据齐全 Δ | 召回@5 Δ | p50 Δ (s) |"
        )
        out.append("|---|---|---|---|---|---|---|")
        # Regression and holdout ask different questions; only the same split compares.
        base = {}
        for run in runs:
            for row in effect_rows(run):
                base.setdefault((row["strategy"], run["split"]), (run, row))
        for run in runs:
            for row in effect_rows(run):
                first, previous = base[row["strategy"], run["split"]]
                if first is run:
                    continue

                def delta(a, b):
                    a, b = (a or {}).get("value"), (b or {}).get("value")
                    return "—" if a is None or b is None else f"{100 * (b - a):+.1f} 点"

                p50 = (
                    "—"
                    if row["p50"] is None or previous["p50"] is None
                    else f"{(row['p50'] - previous['p50']) / 1000:+.1f}"
                )
                out.append(
                    f"| {run['label']} | {row['strategy']} | {delta(previous['verifiable'], row['verifiable'])} | "
                    f"{delta(previous['status'], row['status'])} | {delta(previous['evidence'], row['evidence'])} | "
                    f"{delta(previous['point_recall5'], row['point_recall5'])} | {p50} |"
                )
    out.append("")
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="Finished run directories")
    parser.add_argument("--labels", nargs="*", default=[], help="One label per run")
    parser.add_argument(
        "--arms",
        nargs="*",
        default=[],
        help="One arm name per run, e.g. before before before after ...; the first arm is the baseline",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--review",
        default=REVIEW_NAME,
        help="Review file read in every run, e.g. cloud-review-v2.json from a later judge (#57)",
    )
    parser.add_argument(
        "--headline",
        action="store_true",
        help="Write the external numbers table (#74) instead of the full report card",
    )
    parser.add_argument(
        "--gate",
        action="store_true",
        help="Append the regression gate (#12) and exit 1 on a decline, 2 when it cannot tell",
    )
    parser.add_argument(
        "--freeze",
        type=Path,
        default=ROOT / "eval" / "public_filings" / "freeze.json",
        help="The current freeze record, to say whether the runs used the current frozen set",
    )
    parser.add_argument(
        "--candidates",
        nargs="+",
        type=Path,
        default=[ROOT / "eval" / "public_filings" / "candidates.json"],
        help="The question sets the runs used, matched to each run by its recorded SHA-256; their registered points are the coverage denominator (#70)",
    )
    parser.add_argument(
        "--prices",
        nargs="*",
        default=[],
        help="CNY per million tokens, e.g. input=1 output=2 (default: DeepSeek V4-Flash list price, 2026-10)",
    )
    args = parser.parse_args()
    prices = dict(DEFAULT_PRICES)
    for item in args.prices:
        key, value = item.split("=", 1)
        prices[key] = float(value)
    labels = list(args.labels) + [None] * (len(args.runs) - len(args.labels))
    runs = [
        load_run(path.absolute(), label, args.review)
        for path, label in zip(args.runs, labels, strict=False)
    ]
    if args.arms and len(args.arms) != len(runs):
        raise SystemExit("ARMS_MISMATCH")
    if args.gate and len(set(args.arms)) < 2:
        raise SystemExit("GATE_NEEDS_ARMS")
    registered = registered_points(args.candidates)
    if args.headline:
        freeze = read(args.freeze) if args.freeze else None
        text = headline(runs, args.arms or None, registered, prices, freeze)
    else:
        text = render(runs, prices, args.arms or None, registered)
    status = 0
    if args.gate:
        status, lines = gate(runs, args.arms)
        text += "\n" + "\n".join(lines)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print(
        json.dumps(
            dict(
                runs=[r["label"] for r in runs],
                output=str(args.output),
                gate=status if args.gate else None,
            ),
            ensure_ascii=False,
        )
    )
    return status


if __name__ == "__main__":
    sys.exit(main())
