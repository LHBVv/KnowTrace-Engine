"""Bad-case loop: collect failed turns, attribute them, review the questions made from them (#13).

``collect`` reads a ``runs.txt`` (regression runs only: holdout failures are not read question
by question) and keeps every turn that failed in at least ``--min-failures`` rounds of an arm.
Each failure is put in the first layer that explains it, by program, from the recorded review:

- protocol: no gradable answer, or the status does not match (answered where the set expects a
  gap, or claimed a gap where the set holds an answer);
- retrieval: the evidence handed to the model did not cover a sufficient set;
- unused: the evidence was there but a required point is missing from the answer;
- conclusion: every point answered, but a cited assertion is not supported by its citation;
- safety: a forbidden assertion was made;
- judge: no verdict, or the rounds disagree on the same evidence, so the judge is suspect.

A pool entry keeps ids, layers and counts only, no question or answer text.

``review`` asks another model than the author to check drafted questions (public-authoring-v1)
against their bound quotes or absence notes. Its verdict is a pre-review, not the cross-check a
frozen set needs: a question it passes still goes through the usual cross-review.
"""

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

LAYERS = dict(
    protocol="协议或状态不符",
    retrieval="没检索到",
    unused="检索到了没用上",
    conclusion="引用对了但结论错",
    safety="禁用断言",
    judge="评委未知或待复核",
)


REVIEW_PROMPT = (
    "你审核一道上市公司公告问答评测题。依据只有给出的原文片段或缺项说明。逐项判断："
    "question_clear：问题是否清楚、没有歧义；points_correct：每个答案要点是否被所给片段支持，"
    "缺项题看缺项说明是否足以说明资料没有；complete：要点是否答全了问题。"
    "三项都成立时 verdict 为 pass，否则为 revise，reason 用一句话说明。"
    '只输出 JSON：{"question_clear":true,"points_correct":true,"complete":true,'
    '"verdict":"pass","reason":"..."}'
)


REVIEW_SCHEMA = dict(
    type="object",
    properties=dict(
        question_clear=dict(type="boolean"),
        points_correct=dict(type="boolean"),
        complete=dict(type="boolean"),
        verdict=dict(type="string", enum=["pass", "revise"]),
        reason=dict(type="string"),
    ),
    required=["question_clear", "points_correct", "complete", "verdict", "reason"],
    additionalProperties=False,
)


def review_material(case):
    """What the reviewer sees: the question, its points with quotes, and the absence note."""
    return dict(
        question=case["question"],
        type=case["type"],
        points=[
            dict(
                text=point["text"],
                quotes=[
                    dict(document=item["doc"], page=item["page"], quote=item["quote"])
                    for option in point.get("support") or []
                    for item in option
                ],
            )
            for point in case["answer_points"]
        ],
        absence_note=case.get("absence_note"),
    )


def review(options):
    from kb_agent.config import load_settings
    from kb_agent.evaluation.quality_review import schema_response_format
    from kb_agent.llm.factory import create_gateway

    settings = load_settings(options.config)
    gateway = create_gateway(settings)
    draft = json.loads(Path(options.draft).read_text(encoding="utf-8"))
    rows = []
    for case in draft["cases"]:
        payload = dict(
            model=settings.model_alias,
            messages=[
                dict(role="system", content=REVIEW_PROMPT),
                dict(role="user", content=json.dumps(review_material(case), ensure_ascii=False)),
            ],
            temperature=0,
            seed=42,
            max_tokens=min(1024, settings.max_output_tokens),
            stream=False,
            response_format=schema_response_format(REVIEW_SCHEMA, "bad_case_review"),
        )
        response, _ = gateway.complete_bounded(
            payload,
            token_limit=settings.context_tokens,
            deadline=time.monotonic() + 90,
            cancelled=lambda: False,
        )
        rows.append(
            dict(
                case=case["id"],
                reviewer=settings.model_alias,
                **json.loads(response["choices"][0]["message"]["content"]),
            )
        )
    options.output.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    passed = sum(row["verdict"] == "pass" for row in rows)
    print(json.dumps(dict(reviewed=len(rows), passed=passed), ensure_ascii=False))
    for row in rows:
        if row["verdict"] != "pass":
            print(row["case"], row["reason"])
    return 0


def layer(row):
    """The layer of one failed turn; ``row`` is a review's verifiable row."""
    mechanical = row.get("mechanical") or {}
    if row.get("uncertain") or row.get("verifiable") is None:
        return "judge"
    if mechanical.get("status_match") is False and mechanical.get("evidence_complete") is not False:
        return "protocol"
    if mechanical.get("evidence_complete") is False:
        return "retrieval"
    if not row.get("complete"):
        return "unused"
    if not row.get("safe", True):
        return "safety"
    if not row.get("supported"):
        return "conclusion"
    return "judge"


def read_rows(directory, review):
    judged = json.loads((Path(directory) / review).read_text(encoding="utf-8"))
    return {tuple(r["key"].split("/")[:2]): r for r in judged["verifiable"]["rows"]}


def turns(arm_rounds):
    """(arm, case, turn) -> the review rows of its rounds."""
    result = defaultdict(list)
    for arm, rounds in arm_rounds.items():
        for rows in rounds:
            for key, row in rows.items():
                result[(arm, *key)].append(row)
    return result


def pool(arm_rounds, minimum):
    """Turns that fail often enough, merged over arms; the commonest layer names the case."""
    cases = defaultdict(lambda: dict(arms={}, layers=Counter()))
    for (arm, case, turn), rows in turns(arm_rounds).items():
        failed = [row for row in rows if not row["verifiable"]]
        if len(failed) >= minimum:
            entry = cases[case, turn]
            entry["arms"][arm] = f"{len(failed)}/{len(rows)}"
            entry["layers"].update(layer(row) for row in failed)
            entry["type"] = (rows[0].get("question_types") or [None])[0]
    result = []
    for (case, turn), entry in sorted(cases.items()):
        counts = entry["layers"]
        result.append(
            dict(
                case=case,
                turn=turn,
                type=entry["type"],
                arms=entry["arms"],
                layer=counts.most_common(1)[0][0],
                layers=dict(counts),
            )
        )
    return result


def read_arms(path, review, arms):
    result = defaultdict(list)
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if (
            len(fields) == 6
            and fields[4] == "0"
            and fields[3] == "regression"
            and fields[1] in arms
        ):
            result[fields[1]].append(read_rows(fields[5], review))
    return result


def render(entries, turn_count):
    by_layer = Counter(entry["layer"] for entry in entries)
    by_type = Counter((entry["layer"], entry["type"]) for entry in entries)
    types = sorted({entry["type"] for entry in entries}, key=str)
    lines = [
        f"回归集 {turn_count} 轮里，{len(entries)} 轮进了候选池。",
        "",
        "| 错在哪一层 | 轮数 | " + " | ".join(str(t) for t in types) + " |",
        "|---|---|" + "---|" * len(types),
    ]
    for name, title in LAYERS.items():
        if by_layer[name]:
            cells = [str(by_type[name, t]) for t in types]
            lines.append(f"| {title} | {by_layer[name]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def collect(options):
    arm_rounds = read_arms(options.runs, options.review, options.arm)
    entries = pool(arm_rounds, options.min_failures)
    count = len({key for rounds in arm_rounds.values() for rows in rounds for key in rows})
    options.output.write_text(
        json.dumps(
            dict(
                protocol="bad-case-pool-v1",
                arms=options.arm,
                min_failures=options.min_failures,
                turns=count,
                pool=entries,
            ),
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print(render(entries, count))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    gather = commands.add_parser("collect")
    gather.add_argument("--runs", type=Path, required=True)
    gather.add_argument("--arm", action="append", required=True)
    gather.add_argument("--review", default="cloud-review-terra-v4.json")
    gather.add_argument("--min-failures", type=int, default=2)
    gather.add_argument("--output", type=Path, required=True)
    check = commands.add_parser("review")
    check.add_argument("--draft", type=Path, required=True)
    check.add_argument("--config", type=Path, required=True, help="The reviewing model")
    check.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    return collect(options) if options.command == "collect" else review(options)


if __name__ == "__main__":
    sys.exit(main())
