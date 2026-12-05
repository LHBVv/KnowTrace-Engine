"""How large a change this question set can reliably show, from runs already judged (#119).

A paired comparison over ``n`` questions can only separate a change from noise when it is large
against the spread of the per-question differences. With ``s`` that spread, the smallest change
found 80% of the time at a two-sided 5% level is ``(1.96 + 0.84) * s / sqrt(n)``. ``s`` comes
from same-configuration repeats (A/A: round against round of the same arm), so a gap below this
number is treated as noise in the report card.

Writes numbers only; no model is called.
"""

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

Z = 1.96 + 0.84  # two-sided 5%, power 80%
MARK_BEGIN, MARK_END = "<!-- detectable:begin -->", "<!-- detectable:end -->"


def read_rounds(runs, review):
    """label -> rounds, each ``{(case, turn): passed}`` with its splits merged."""
    arms = defaultdict(lambda: defaultdict(list))
    for line in Path(runs).read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) == 6 and fields[4] == "0":
            arms[fields[1]][fields[3]].append(Path(fields[5]))
    result = {}
    for label, splits in arms.items():
        rounds = []
        for i in range(min(len(directories) for directories in splits.values())):
            merged = {}
            for directories in splits.values():
                judged = json.loads((directories[i] / review).read_text(encoding="utf-8"))
                for row in judged["verifiable"]["rows"]:
                    merged[tuple(row["key"].split("/")[:2])] = bool(row["verifiable"])
            rounds.append(merged)
        result[label] = rounds
    return result


def pair_sd(first, second, keys):
    """Spread of the per-question differences between two sets of rounds, averaged per side."""
    differences = [
        sum(r[k] for r in second) / len(second) - sum(r[k] for r in first) / len(first)
        for k in keys
    ]
    return statistics.pstdev(differences)


def noise(rounds, keys):
    """A/A: spread of one round against another of the same arm, and their pass-rate gaps."""
    spreads, gaps = [], []
    for a, b in combinations(rounds, 2):
        spreads.append(pair_sd([a], [b], keys))
        gaps.append(abs(sum(a[k] for k in keys) - sum(b[k] for k in keys)) / len(keys))
    return statistics.mean(spreads), max(gaps)


def detectable(spread, questions, repeats=1):
    """Smallest change found 80% of the time; averaging repeats shrinks the noise by sqrt(r)."""
    return Z * spread / math.sqrt(repeats) / math.sqrt(questions)


def build(options):
    rounds = read_rounds(options.runs, options.review)
    tuned = set(json.loads(Path(options.tuned).read_text(encoding="utf-8")))
    labels = list(rounds)
    keys = sorted(set.intersection(*(set(r) for rs in rounds.values() for r in rs)))
    holdout = {tuple(k) for k in json.loads(Path(options.holdout).read_text(encoding="utf-8"))}
    untuned = [k for k in keys if k[0] not in tuned or k in holdout]
    per_arm = {label: noise(rounds[label], untuned) for label in labels}
    spread = statistics.mean(value[0] for value in per_arm.values())
    rows = [
        ("未调参加留出，3 轮平均", len(untuned), 3),
        ("未调参加留出，1 轮", len(untuned), 1),
        ("全部，3 轮平均", len(keys), 3),
        ("全部，1 轮", len(keys), 1),
        ("旧盲测集 20 题，1 轮", 20, 1),
        ("#121 盲测集 70 题，1 轮", 70, 1),
        ("#121 盲测集 70 题，3 轮平均", 70, 3),
    ]
    lines = [
        MARK_BEGIN,
        "",
        "## 最小可检出幅度（#119）",
        "",
        f"同一配置两轮之间，每题差异的标准差约 {spread:.3f}（{'、'.join(labels)} 三组平均，"
        f"未调参加留出 {len(untuned)} 轮）。同配置两轮的通过率最多差 "
        + "、".join(f"{label} {per_arm[label][1] * 100:.1f} 分" for label in labels)
        + "。下表是配对比较能以 80% 把握检出（双侧 5%）的最小差距，比它小的差异一律不写成结论。"
        "这是只算重复噪声的下限，两种配置逐题差异更大时，实际要更大的差距。",
        "",
        "| 比较范围 | 题数 | 重复 | 最小可检出幅度 |",
        "|---|---|---|---|",
    ]
    for title, questions, repeats in rows:
        value = detectable(spread, questions, repeats)
        lines.append(f"| {title} | {questions} | {repeats} | {value * 100:.1f} 分 |")
    real = {f"{a}→{b}": pair_sd(rounds[a], rounds[b], untuned) for a, b in combinations(labels, 2)}
    lines += [
        "",
        "实测配置之间，三轮平均后的每题差异标准差与对应的最小可检出幅度："
        + "；".join(
            f"{name} {value:.3f}，{detectable(value, len(untuned)) * 100:.1f} 分"
            for name, value in real.items()
        )
        + "。",
        "",
        MARK_END,
    ]
    return "\n".join(lines)


def insert_section(path, section):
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
    parser.add_argument("--tuned", type=Path, required=True, help="JSON list of tuned case ids")
    parser.add_argument("--holdout", type=Path, required=True, help="JSON list of [case, turn]")
    parser.add_argument("--review", default="cloud-review-terra-v4.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--insert-into", type=Path, nargs="*", default=[])
    options = parser.parse_args()
    section = build(options)
    options.output.write_text(section + "\n", encoding="utf-8")
    for path in options.insert_into:
        insert_section(path, section)
    print(section)
    return 0


if __name__ == "__main__":
    sys.exit(main())
