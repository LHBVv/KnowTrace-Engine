"""How the figures in answers relate to the text they cite, over finished public runs (#29).

Usage: python -X utf8 scripts/number_check_report.py <run directory ...> [--arms NAME ...] --output OUT.md

For every claim of every answer, each value figure is classified against the cited
segments' full text (``kb_agent.grounding.number_check``): verbatim, converted between money
units, sign only, derived from the answer's own supported figures, or missing. Money figures
the cited text gives are then checked for their unit, money and count figures for their
period (the column header above the cited row; measured only), and money figures for their
scope (consolidated or parent company, from the statement title above; measured only). Per
run and strategy the tables count
figures by class; with ``--arms`` each arm also gets its pooled share. Numbers and question
IDs only: no answer, claim or quote text is written. No model is called.
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kb_agent.grounding.number_check import (  # noqa: E402
    PERIODS,
    SCOPES,
    check_answer,
    check_periods,
    check_scopes,
    check_units,
)

CLASSES = ("verbatim", "converted", "sign", "derived", "missing")
UNITS = ("unit_ok", "unit_mismatch", "unit_unknown")
# The public corpus names its filings code_year_type (600519_2025_annual.pdf).
REPORT_YEAR = re.compile(r"_((?:19|20)\d{2})_(?:annual|half)")
REASONS = {
    "no_claim_period": "结论没写期间",
    "line_not_found": "找不到所在行",
    "no_header": "上方没有期间表头",
    "count_differs": "表头列数与该行数字个数不同",
    "change_column": "落在增减列",
    "no_report_year": "不知道报告年份",
    "ambiguous": "多处出现、期间不一",
}
SCOPE_REASONS = {
    "unstated": "结论没写口径（按合并读）",
    "no_statement": "上方没有报表标题",
    "ambiguous": "合并与母公司报表里都有这个数",
    "mixed_claim": "结论同时写了合并与母公司",
}


def claims_of(case):
    """(claim text, cited quotes) for every claim of one answer."""
    answer = case.get("result") or {}
    return [
        (claim["text"], [c.get("supporting_quote", "") for c in claim.get("citations") or []])
        for claim in answer.get("claims") or []
    ]


def run_counts(directory):
    """strategy -> (Counter of classes, claims with figures, question ids with a missing figure)."""
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    result = defaultdict(lambda: [Counter(), 0, set()])
    for case in report["cases"]:
        entry = result[case["strategy"]]
        for checked in check_answer(claims_of(case)):
            if checked:
                entry[1] += 1
            for _, label in checked:
                entry[0][label] += 1
                if label == "missing":
                    entry[2].add(case["case_id"])
    return result


def unit_counts(directory):
    """strategy -> (Counter of unit labels over cited money figures, ids with a mismatch)."""
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    result = defaultdict(lambda: [Counter(), set()])
    for case in report["cases"]:
        entry = result[case["strategy"]]
        for checked in check_units(claims_of(case)):
            for _, label in checked:
                entry[0][label] += 1
                if label == "unit_mismatch":
                    entry[1].add(case["case_id"])
    return result


def report_year(citations):
    """The cited filing's report year, from the public corpus' file names; None if unknown."""
    for citation in citations:
        match = REPORT_YEAR.search((citation.get("source") or {}).get("source") or "")
        if match:
            return int(match.group(1))
    return None


def period_counts(directory):
    """strategy -> (Counter of period labels, Counter of unknown reasons, ids with a mismatch)."""
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    result = defaultdict(lambda: [Counter(), Counter(), set()])
    for case in report["cases"]:
        entry = result[case["strategy"]]
        claims = [
            (claim["text"], [c.get("supporting_quote", "") for c in claim.get("citations") or []],
             report_year(claim.get("citations") or []))
            for claim in (case.get("result") or {}).get("claims") or []
        ]  # fmt: skip
        for checked in check_periods(claims):
            for _, label, reason in checked:
                entry[0][label] += 1
                if reason is not None:
                    entry[1][reason] += 1
                if label == "period_mismatch":
                    entry[2].add(case["case_id"])
    return result


def scope_counts(directory):
    """strategy -> (Counter of scope labels, Counter of reasons, ids with a mismatch)."""
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    result = defaultdict(lambda: [Counter(), Counter(), set()])
    for case in report["cases"]:
        entry = result[case["strategy"]]
        for checked in check_scopes(claims_of(case)):
            for _, label, reason in checked:
                entry[0][label] += 1
                if reason is not None:
                    entry[1][reason] += 1
                if label == "scope_mismatch":
                    entry[2].add(case["case_id"])
    return result


def share(counter, label):
    total = sum(counter.values())
    return f"{counter[label]}（{100 * counter[label] / total:.1f}%）" if total else "—"


def ids(questions):
    return "、".join(sorted(questions, key=lambda k: (len(k), k))) or "—"


def render(runs, arms):
    pooled_arms = len(set(arms)) > 1 or arms[0] != "全部"
    out = ["# 数字与出处核对（#29）", ""]
    out.append(
        "回答里每个数值（不含年份、序号、表格单元格坐标）在它所引的原文里查：原样出现＝原样；按元、千元、万元、亿元换算后"
        "在回答的精度上一致＝换算；只差正负号（表格把下降写成负数）＝符号；都不是＝找不到（例如模型自己算的差额）。"
        "找不到的数若等于同一回答里另两个有出处的数之差或增减幅，记为推算。期间与合并/母公司口径见后两节。程序判定，不调用模型。"
    )
    out.append("")
    out.append(
        "| 运行 | 策略 | 含数字的结论 | 数字 | 原样 | 换算 | 符号 | 推算 | 找不到 | 有“找不到”的题 |"
    )
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    pooled = defaultdict(Counter)
    for (label, directory), arm in zip(runs, arms, strict=True):
        for strategy, (counter, claims, missing) in sorted(run_counts(directory).items()):
            pooled[(arm, strategy)].update(counter)
            out.append(
                f"| {label} | {strategy} | {claims} | {sum(counter.values())} | "
                + " | ".join(share(counter, c) for c in CLASSES)
                + f" | {ids(missing)} |"
            )
    if pooled_arms:
        out.append("")
        out.append("| 臂 | 策略 | 数字 | 原样 | 换算 | 符号 | 推算 | 找不到 |")
        out.append("|---|---|---|---|---|---|---|---|")
        for (arm, strategy), counter in pooled.items():
            out.append(
                f"| {arm} | {strategy} | {sum(counter.values())} | "
                + " | ".join(share(counter, c) for c in CLASSES)
                + " |"
            )
    out.append("")
    out.append("## 金额单位（第三步）")
    out.append("")
    out.append(
        "有出处的金额（原样、换算或符号）再看单位：所引的数后面写着单位（300.01亿元），或它所在的表格行声明了单位"
        "（“单位：千元”）或它上方最近的“单位”行声明了单位（“单位：股、个、外币”会清空人民币单位，“编制单位”不算），就按那个单位折成元，"
        "与结论在它的精度上相等＝单位一致，都不相等＝单位不符（例如千元表里的 303,511,993 写成 303,511,993 元）；"
        "所引原文没给出单位＝单位未知。"
    )
    out.append("")
    out.append("| 运行 | 策略 | 有出处的金额 | 单位一致 | 单位不符 | 单位未知 | 有“单位不符”的题 |")
    out.append("|---|---|---|---|---|---|---|")
    pooled_units = defaultdict(Counter)
    for (label, directory), arm in zip(runs, arms, strict=True):
        for strategy, (counter, mismatched) in sorted(unit_counts(directory).items()):
            pooled_units[(arm, strategy)].update(counter)
            out.append(
                f"| {label} | {strategy} | {sum(counter.values())} | "
                + " | ".join(share(counter, u) for u in UNITS)
                + f" | {ids(mismatched)} |"
            )
    if pooled_arms:
        out.append("")
        out.append("| 臂 | 策略 | 有出处的金额 | 单位一致 | 单位不符 | 单位未知 |")
        out.append("|---|---|---|---|---|---|")
        for (arm, strategy), counter in pooled_units.items():
            out.append(
                f"| {arm} | {strategy} | {sum(counter.values())} | "
                + " | ".join(share(counter, u) for u in UNITS)
                + " |"
            )
    out.append("## 期间（第四步，只量）")
    out.append("")
    out.append(
        "有出处的金额和个数（百分数是增减，不算）再看期间：在所引原文里找到这个数所在的行，取它上方最近的表头"
        "（“2025年 2024年 本年比上年增减(%)”这样一行），按列对齐读出它属于哪一期；“本报告期、上年同期、期末、期初”"
        "按所引报告的年份折成年。与结论里离这个数最近的年份或“本期/上期”相同＝期间一致，不同＝期间不符；"
        "读不出来＝期间未知，并按原因计数。报告年份取自公开语料的文件名。"
    )
    out.append("")
    out.append(
        "| 运行 | 策略 | 有出处的金额与个数 | 期间一致 | 期间不符 | 期间未知 | 未知的原因 | 有“期间不符”的题 |"
    )
    out.append("|---|---|---|---|---|---|---|---|")
    pooled_periods = defaultdict(lambda: [Counter(), Counter()])
    for (label, directory), arm in zip(runs, arms, strict=True):
        for strategy, (counter, reasons, mismatched) in sorted(period_counts(directory).items()):
            pooled_periods[(arm, strategy)][0].update(counter)
            pooled_periods[(arm, strategy)][1].update(reasons)
            why = "；".join(f"{REASONS[r]} {n}" for r, n in reasons.most_common()) or "—"
            out.append(
                f"| {label} | {strategy} | {sum(counter.values())} | "
                + " | ".join(share(counter, p) for p in PERIODS)
                + f" | {why} | {ids(mismatched)} |"
            )
    if pooled_arms:
        out.append("")
        out.append(
            "| 臂 | 策略 | 有出处的金额与个数 | 期间一致 | 期间不符 | 期间未知 | 未知的原因 |"
        )
        out.append("|---|---|---|---|---|---|---|")
        for (arm, strategy), (counter, reasons) in pooled_periods.items():
            why = "；".join(f"{REASONS[r]} {n}" for r, n in reasons.most_common()) or "—"
            out.append(
                f"| {arm} | {strategy} | {sum(counter.values())} | "
                + " | ".join(share(counter, p) for p in PERIODS)
                + f" | {why} |"
            )
    out.append("")
    out.append("## 合并与母公司口径（第五步，只量）")
    out.append("")
    out.append(
        "有出处的金额再看口径：在所引原文里找到这个数所在的行，取它上方最近的报表标题（合并或母公司的资产负债表、"
        "利润表、现金流量表、权益变动表）。结论写了“合并”或“母公司”（“归属于母公司股东”不算）而与报表相同＝口径一致，"
        "不同＝口径不符；结论没写口径时按合并读：所引是合并报表＝一致，是母公司报表＝不符。上方没有报表标题、"
        "或两种报表里都有这个数、或结论在这个数的分句里同时写了合并与母公司（在比较两者）＝口径未知。千分位逗号不算分句。"
    )
    out.append("")
    out.append(
        "| 运行 | 策略 | 有出处的金额 | 口径一致 | 口径不符 | 口径未知 | 原因 | 有“口径不符”的题 |"
    )
    out.append("|---|---|---|---|---|---|---|---|")
    pooled_scopes = defaultdict(lambda: [Counter(), Counter()])
    for (label, directory), arm in zip(runs, arms, strict=True):
        for strategy, (counter, reasons, mismatched) in sorted(scope_counts(directory).items()):
            pooled_scopes[(arm, strategy)][0].update(counter)
            pooled_scopes[(arm, strategy)][1].update(reasons)
            why = "；".join(f"{SCOPE_REASONS[r]} {n}" for r, n in reasons.most_common()) or "—"
            out.append(
                f"| {label} | {strategy} | {sum(counter.values())} | "
                + " | ".join(share(counter, s) for s in SCOPES)
                + f" | {why} | {ids(mismatched)} |"
            )
    if pooled_arms:
        out.append("")
        out.append("| 臂 | 策略 | 有出处的金额 | 口径一致 | 口径不符 | 口径未知 | 原因 |")
        out.append("|---|---|---|---|---|---|---|")
        for (arm, strategy), (counter, reasons) in pooled_scopes.items():
            why = "；".join(f"{SCOPE_REASONS[r]} {n}" for r, n in reasons.most_common()) or "—"
            out.append(
                f"| {arm} | {strategy} | {sum(counter.values())} | "
                + " | ".join(share(counter, s) for s in SCOPES)
                + f" | {why} |"
            )
    out.append("")
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--arms", nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    arms = args.arms or ["全部"] * len(args.runs)
    if len(arms) != len(args.runs):
        raise SystemExit("ARMS_MISMATCH")
    runs = [(path.name, path) for path in args.runs]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render(runs, arms), encoding="utf-8")
    print(json.dumps(dict(runs=len(runs), output=str(args.output)), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
