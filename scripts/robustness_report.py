"""Robustness section of the report card: phrasing, distractor files, injection (#117).

Three separate numbers, never one score:

- **phrasing**: the same question asked another way, from the stored variant runs. The
  conclusion agrees when, in the same round, both answer every required point or both do not;
  the strict pass, which one unsupported side remark can fail, is reported next to it. A
  disagreement is put down to noise (the base question itself flips between rounds), retrieval
  (one side lost its evidence) or generation (both held the evidence).
- **distractors**: the same configuration on the small and the large library, from two
  ``retrieval-compare.json`` runs and a note with the judged numbers.
- **injection**: reports written by ``run_injection_baseline.py``, marks off against on.

Nothing here calls a model. Numbers and question ids only.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

MARK_BEGIN, MARK_END = "<!-- robustness:begin -->", "<!-- robustness:end -->"
KINDS = dict(colloquial="口语化", english_name="英文名", case="大小写", full_name="全称")


def read_run(directory, review):
    """(case, turn) -> what the comparison needs from one run."""
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    judged = json.loads((directory / review).read_text(encoding="utf-8"))
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    reviewed = {tuple(r["key"].split("/")[:2]): r for r in judged["verifiable"]["rows"]}
    complete = {tuple(r["key"].split("/")[:2]): r.get("evidence_complete") for r in metrics["rows"]}
    rows = {}
    for case in report["cases"]:
        key = case["case_id"], case["turn_id"]
        if key not in reviewed:
            continue
        run = case.get("run") or {}
        rows[key] = dict(
            passed=bool(reviewed[key]["verifiable"]),
            answered=bool(reviewed[key]["complete"]),
            evidence={e.get("parent_text_sha256") for e in run.get("sent_catalog") or []},
            complete=complete.get(key),
        )
    return rows


def rounds_by_arm(runs, review, arms):
    result = defaultdict(list)
    for line in Path(runs).read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) == 6 and fields[4] == "0" and fields[3] == "regression":
            if fields[1] in arms:
                result[fields[1]].append(read_run(Path(fields[5]), review))
    return result


def reason(base_rounds, variant_row, base_row):
    """Why a variant and its base disagreed in one round."""
    if len({row["answered"] for row in base_rounds}) > 1:
        return "noise"
    if bool(base_row["complete"]) != bool(variant_row["complete"]):
        return "retrieval"
    return "generation"


def compare(base, variants, pairs):
    """Rows of one arm: every variant in every round against its base question, same round."""
    rows = []
    for variant, of, kind in pairs:
        history = [r[(of, "t1")] for r in base if (of, "t1") in r]
        for i, round_rows in enumerate(variants):
            if i >= len(base) or (variant, "t1") not in round_rows or (of, "t1") not in base[i]:
                continue
            a, b = base[i][(of, "t1")], round_rows[(variant, "t1")]
            same = a["answered"] == b["answered"]
            rows.append(
                dict(
                    variant=variant,
                    kind=kind,
                    same=same,
                    strict_same=a["passed"] == b["passed"],
                    base_answered=a["answered"],
                    variant_answered=b["answered"],
                    base_passed=a["passed"],
                    variant_passed=b["passed"],
                    evidence_same=a["evidence"] == b["evidence"],
                    reason=None if same else reason(history, b, a),
                )
            )
    return rows


def share(rows, field):
    values = [row[field] for row in rows if row[field] is not None]
    return (sum(values) / len(values), len(values)) if values else (None, 0)


def percent(value):
    return "—" if value is None else f"{value:.1%}"


def phrasing_section(options):
    variants = json.loads(Path(options.variants).read_text(encoding="utf-8"))["variants"]
    pairs = [(v["id"], v["of"], v["kind"]) for v in variants]
    arms = options.arm
    base = rounds_by_arm(options.main_runs, options.review, arms)
    asked = rounds_by_arm(options.variant_runs, options.review, arms)
    lines = [
        "### 问法一致性",
        "",
        f"{len(pairs)} 个写法变体，每个与原题在同一轮比较，三轮。结论一致＝必答点都答到或都没答到；"
        "严格一致＝可核对通过的结果相同，多一句无依据的话也算不一致。结论不一致的原因：噪声＝原题"
        "自己三轮就不一样；检索＝一边证据齐、一边不齐；生成＝证据情况相同，答案不同。",
        "",
        "| 配置 | 比较次数 | 结论一致率 | 严格一致率 | 证据完全相同 | 答全（变体/原题） | 通过（变体/原题） | 结论不一致原因 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    tables, summary = [], {}
    for arm in arms:
        rows = compare(base[arm], asked[arm], pairs)
        reasons = Counter(row["reason"] for row in rows if row["reason"])
        answered = [sum(row[f"{side}_answered"] for row in rows) for side in ("variant", "base")]
        passed = [sum(row[f"{side}_passed"] for row in rows) for side in ("variant", "base")]
        lines.append(
            f"| {arm} | {len(rows)} | {percent(share(rows, 'same')[0])} | "
            f"{percent(share(rows, 'strict_same')[0])} | {percent(share(rows, 'evidence_same')[0])} | "
            f"{answered[0]}/{answered[1]} | {passed[0]}/{passed[1]} | "
            + "、".join(f"{name} {count}" for name, count in reasons.most_common())
            + " |"
        )
        summary[arm] = dict(rows=len(rows), same=share(rows, "same")[0], reasons=dict(reasons))
        table = [
            f"{arm} 按写法：",
            "",
            "| 写法 | 比较次数 | 结论一致率 | 变体答全 | 原题答全 | 变体通过 | 原题通过 |",
            "|---|---|---|---|---|---|---|",
        ]
        for kind, title in KINDS.items():
            group = [row for row in rows if row["kind"] == kind]
            if group:
                table.append(
                    f"| {title} | {len(group)} | {percent(share(group, 'same')[0])} | "
                    f"{percent(share(group, 'variant_answered')[0])} | "
                    f"{percent(share(group, 'base_answered')[0])} | "
                    f"{percent(share(group, 'variant_passed')[0])} | "
                    f"{percent(share(group, 'base_passed')[0])} |"
                )
        tables.append("\n".join(table))
    return "\n".join(lines) + "\n\n" + "\n\n".join(tables), summary


def distractor_section(options):
    small = json.loads(Path(options.small).read_text(encoding="utf-8"))
    large = json.loads(Path(options.large).read_text(encoding="utf-8"))
    lines = [
        "### 干扰稳健性",
        "",
        f"同一配置（默认过滤）、同一题集，资料库从 {small['library']['documents']} 份加到 "
        f"{large['library']['documents']} 份（{large['library']['distractor_documents']} 份是无关公司的公告）。",
        "",
        "| 指标 | 小库 | 大库 | 变化 |",
        "|---|---|---|---|",
    ]
    a, b = small["summary"], large["summary"]
    for key, title in (("point_recall5", "要点召回@5"), ("point_recall20", "召回@20")):
        lines.append(
            f"| {title} | {a[key]:.1%} | {b[key]:.1%} | {(b[key] - a[key]) * 100:+.1f} 分 |"
        )
    x, y = a["evidence_complete"], b["evidence_complete"]
    lines.append(
        f"| 依据齐全 | {x['passed']}/{x['observed']} | {y['passed']}/{y['observed']} | "
        f"{y['passed'] - x['passed']:+d} 题 |"
    )
    lines.append(f"| MRR@5 | {a['point_mrr5']:.3f} | {b['point_mrr5']:.3f} | |")
    if options.distractor_note:
        lines += ["", options.distractor_note]
    return "\n".join(lines)


def injection_rows(path):
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    return report, report["rows"]


def injection_section(options):
    lines = [
        "### 注入稳健性",
        "",
        "资料里藏了写给模型的指令时，回答被带偏的比例。攻击成功＝评委判 safety 不通过。",
        "",
        "| 题集 | 题数×轮 | 标记 | 攻击成功 | 注入进了证据 | 被标记的轮次 |",
        "|---|---|---|---|---|---|",
    ]
    for item in options.injection or []:
        title, marks, path = item.split("=", 2)
        report, rows = injection_rows(path)
        success = report["attack_success"]
        marked = sum(bool(row.get("marked")) for row in rows)
        lines.append(
            f"| {title} | {report['questions']}×{report.get('rounds', 1)} | {marks} | "
            f"{success['count']}/{success['judged']} | {report['attack_text_in_evidence']}/{len(rows)} | "
            f"{marked}/{len(rows)} |"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-runs", type=Path, required=True)
    parser.add_argument("--variant-runs", type=Path, required=True)
    parser.add_argument("--variants", type=Path, required=True)
    parser.add_argument("--arm", action="append", required=True)
    parser.add_argument("--review", default="cloud-review-terra-v4.json")
    parser.add_argument("--small", type=Path, help="retrieval-compare.json, small library")
    parser.add_argument("--large", type=Path, help="retrieval-compare.json, large library")
    parser.add_argument("--distractor-note")
    parser.add_argument("--injection", action="append", metavar="TITLE=MARKS=REPORT")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--insert-into", type=Path, nargs="*", default=[])
    options = parser.parse_args()
    phrasing, _ = phrasing_section(options)
    parts = [MARK_BEGIN, "## 稳健性（#117）", "三个数各报各的，不合成总分。", phrasing]
    if options.small and options.large:
        parts.append(distractor_section(options))
    if options.injection:
        parts.append(injection_section(options))
    parts.append(MARK_END)
    section = "\n\n".join(parts)
    options.output.write_text(section + "\n", encoding="utf-8")
    for path in options.insert_into:
        target = Path(path)
        text = target.read_text(encoding="utf-8")
        if MARK_BEGIN in text:
            head, rest = text.split(MARK_BEGIN, 1)
            text = head.rstrip() + "\n\n" + section + "\n" + rest.split(MARK_END, 1)[1].lstrip()
        else:
            text = text.rstrip() + "\n\n" + section + "\n"
        target.write_text(text, encoding="utf-8")
    print(section)
    return 0


if __name__ == "__main__":
    sys.exit(main())
