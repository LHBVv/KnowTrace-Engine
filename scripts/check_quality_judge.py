"""Judge controls: validate the frozen v1 pairs, or validate, run and summarize v2 (#57).

Without ``--fixture`` this validates the frozen self-authored v1 controls without running a
model; their offline live driver is frozen at v0.4-offline-final, so ``--run`` alone stops.

With ``--fixture`` (a judge-controls-v2 file built by build_judge_controls.py):

- alone: validate it and print its counts, no model;
- ``--run --config judge.toml --output DIR``: judge every item twice with the model the
  configuration names (the second pass shuffles the citations) and write DIR/report.json
  (judgments, summary, usage) and DIR/calls.json. Only the configuration's model fields are
  used; no library, retrieval or source file is opened. DIR must be new;
- ``--summarize DIR ... --output FILE``: one summary over several runs of the same fixture,
  one block per reviewer label.

Inputs from the sealed blind set (by path or by file SHA-256) are refused.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kb_agent.config import load_settings  # noqa: E402
from kb_agent.evaluation import judge_constructed as constructed  # noqa: E402
from kb_agent.evaluation import judge_controls as controls  # noqa: E402
from kb_agent.evaluation.common import evaluation_output_root  # noqa: E402
from kb_agent.evaluation.judge_controls import load  # noqa: E402
from kb_agent.evaluation.quality_review import review_budget  # noqa: E402
from kb_agent.evaluation.recording import RecordedGateway, write_json  # noqa: E402


def create_gateway(settings):
    from kb_agent.llm.factory import create_gateway as factory

    return factory(settings)


def sealed():
    return constructed.sealed_hashes(json.loads(constructed.SEALED_SOURCE.read_text("utf-8")))


def target(path):
    result = evaluation_output_root(path.absolute())
    constructed.refuse_blind(paths=[result])
    return result


def reviewer(settings, label):
    provider = getattr(settings, "llm_provider_label", None) or settings.llm_provider
    return dict(
        label=label or f"{provider}:{settings.model_alias}",
        llm_provider=settings.llm_provider,
        llm_provider_label=getattr(settings, "llm_provider_label", None),
        model_alias=settings.model_alias,
        llm_thinking=settings.llm_thinking,
        llm_reasoning_effort=getattr(settings, "llm_reasoning_effort", None),
        llm_send_temperature=getattr(settings, "llm_send_temperature", True),
        review_output_tokens=review_budget(settings),
        llm_response_format=settings.llm_response_format,
    )


def run(args, data, sha):
    if args.config is None or args.output is None:
        raise SystemExit("--run needs --config and --output")
    constructed.refuse_blind(paths=[args.config.absolute()])
    settings = load_settings(args.config)
    directory = target(args.output)
    directory.mkdir(parents=True, exist_ok=False)
    gateway = RecordedGateway(create_gateway(settings), directory / "calls.json")
    report = {}
    review = controls.REVIEWS[args.review]
    try:
        controls.execute_v2(
            directory,
            data,
            sha,
            gateway,
            settings,
            report,
            reviewer=reviewer(settings, args.label),
            review=review,
            seed=args.shuffle_seed,
            limit=args.limit,
            check=lambda: None,
            progress=lambda *a, **k: None,
        )
    finally:
        overall = (report.get("summary") or {}).get("overall") or {}
        print(
            json.dumps(
                dict(
                    output=str(directory),
                    execution=report.get("execution"),
                    judgments=len(report.get("judgments", [])),
                    false_accept=overall.get("false_accept"),
                    false_reject=overall.get("false_reject"),
                    unknown=overall.get("unknown"),
                    cost=report.get("cost"),
                ),
                ensure_ascii=False,
            ),
            flush=True,
        )
    return 0 if report.get("execution") == "completed" else 1


def summarize(args, data, sha):
    if args.output is None:
        raise SystemExit("--summarize needs --output")
    runs = []
    for directory in args.summarize:
        constructed.refuse_blind(paths=[directory.absolute()])
        runs.append(json.loads((directory / "report.json").read_text(encoding="utf-8")))
    result = controls.summary_v2(data, sha, runs)
    output = target(args.output)
    if output.exists():
        raise SystemExit(f"OUTPUT_EXISTS {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, result)
    print(json.dumps(dict(output=str(output), reviewers=list(result["by_reviewer"]))))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Judge a v2 fixture (needs --fixture)")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--fixture", type=Path, help="A judge-controls-v2 fixture")
    parser.add_argument("--output", type=Path, help="New run directory, or summary file")
    parser.add_argument("--label", help="Reviewer label, default provider:model")
    parser.add_argument("--review", choices=sorted(controls.REVIEWS), default="v2")
    parser.add_argument("--shuffle-seed", default=controls.SHUFFLE_SEED)
    parser.add_argument(
        "--limit", type=int, help="Judge only the first N items (a smoke or pilot run)"
    )
    parser.add_argument("--summarize", nargs="+", type=Path, help="Finished v2 run directories")
    args = parser.parse_args()
    if args.fixture is None:
        if args.run:
            parser.error(
                "The offline live driver is frozen at v0.4-offline-final; "
                "--run needs a judge-controls-v2 --fixture."
            )
        data, sha = load(load_settings(args.config))
        print(json.dumps(dict(cases=len(data["cases"]), dataset_sha256=sha, model_started=False)))
        return 0
    data, sha = controls.load_v2(args.fixture.absolute(), sealed=sealed())
    if args.run:
        return run(args, data, sha)
    if args.summarize:
        return summarize(args, data, sha)
    counts = controls.validate_v2(data)
    print(json.dumps(dict(items=len(data["items"]), counts=counts, fixture_sha256=sha)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
