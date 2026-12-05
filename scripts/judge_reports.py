"""K7 (#44, #91): judge finished briefings with judge v4, section by section.

Each input is a finished briefing as ``GET /reports/{id}`` returned it (saved as JSON):
every sentence's support by its own quotes, and each section's relevance to its
question; sentences the program review left out are counted, not judged again. Writes
``review.json`` and ``summary.md`` to a new output directory. The key comes from the
environment variable the judge settings name.

With ``--snapshot`` (the library's frozen snapshot) each quote also gets the money unit the
filing declares for its statements; without it only a quote's own unit line is used.

Usage: judge_reports.py <report.json>... --config <judge.toml> --output <new dir> [--snapshot <s>]
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kb_agent.evaluation import report_eval, unit_context  # noqa: E402
from kb_agent.evaluation.quality_review import PROTOCOL_V4, RUBRIC_V4  # noqa: E402
from kb_agent.evaluation.recording import RecordedGateway, write_json  # noqa: E402


def load(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if value.get("state") != "completed" or not isinstance(value.get("report"), dict):
        raise ValueError(f"REPORT_NOT_COMPLETED {path}")
    return value["report_id"], value["report"]


def render(result):
    def rate(pair):
        return (
            f"{pair['n']}/{pair['of']}（{pair['n'] / pair['of'] * 100:.1f}%）"
            if pair["of"]
            else "—"
        )

    out = [
        "# 简报评审（评委 v4）",
        "",
        f"评委 {result['judge']}，协议 {result['review_protocol']}。句子按所引原文判支持；每节判是否回答了它的问题；"
        "程序评审已删去的句子只计数、不再判。",
        "",
        "| 简报 | 句子 | 句子有依据 | 节直接回答 | 程序删去 |",
        "|---|---|---|---|---|",
    ]
    for report in result["reports"]:
        out.append(
            f"| {report['report_id'][:8]} | {report['sentences']} | {rate(report['sentences_supported'])} | "
            f"{rate(report['sections_direct'])} | {report['left_out']} |"
        )
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path)
    args = parser.parse_args()
    from kb_agent.config import load_settings
    from kb_agent.llm.factory import create_gateway

    reports = [load(path) for path in args.reports]
    declared = (
        unit_context.declarations(json.loads(args.snapshot.read_text(encoding="utf-8")))
        if args.snapshot
        else None
    )
    args.output.mkdir(parents=True, exist_ok=False)
    settings = load_settings(args.config)
    gateway = RecordedGateway(create_gateway(settings), args.output / "review-calls.json")
    result = dict(review_protocol=PROTOCOL_V4, rubric=RUBRIC_V4, judge=settings.model_alias,
                  reports=[], judgments=[])  # fmt: skip
    for report_id, report in reports:
        judgments = report_eval.judge(report_id, report, gateway, settings, declared=declared)
        result["judgments"] += judgments
        result["reports"].append(report_eval.summarize(report_id, report, judgments))
        write_json(args.output / "review.json", result)
    result["calls"] = len(gateway.calls)
    write_json(args.output / "review.json", result)
    (args.output / "summary.md").write_text(render(result), encoding="utf-8")
    print(json.dumps(dict(calls=result["calls"], reports=result["reports"]), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
