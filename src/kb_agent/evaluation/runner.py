"""统一评测：检索实跑、生成回放或Agent运行报告汇总；不启动或调用Qwen。"""

import sys
from contextlib import redirect_stdout
from pathlib import Path

from kb_agent.config import ConfigError, load_settings
from kb_agent.evaluation import agent, grounding, quality, retrieval
from kb_agent.evaluation.common import evaluation_output_root
from kb_agent.model_assets import ROOT
from kb_agent.observability.anonymous_log import (
    LogArgumentParser,
    LogFailure,
    RunLog,
    run_isolated_cli,
)


def main(*, diagnostic_stream=None, protocol_stream=None):
    log = RunLog("evaluation", stream=diagnostic_stream)
    parser = LogArgumentParser(log=log, description=__doc__)
    parser.add_argument(
        "--suite", choices=("retrieval", "grounding", "agent", "quality"), default="retrieval"
    )
    parser.add_argument("--dataset", type=Path, help="指定冻结题集；默认内置自编题集")
    parser.add_argument(
        "--baseline", type=Path, help="之前的报告；Agent须为原始driver报告；控制文件须在规则中获准"
    )
    parser.add_argument(
        "--responses", type=Path, help="生成回放材料；Agent须为check_agent_e2e的原始report.json"
    )
    parser.add_argument(
        "--register-only", action="store_true", help="仅登记生成材料，不标记为已执行"
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument("--human-review", type=Path, help="Quality人工复核JSON；须逐文件获准")
    parser.add_argument(
        "--experiment-variable",
        action="append",
        default=[],
        choices=agent.EXPERIMENTS,
        help="Agent原始报告对照时允许变化的源码/提示/协议哈希",
    )
    with redirect_stdout(protocol_stream if protocol_stream is not None else sys.stdout):
        args = parser.parse_args()
    if args.suite == "retrieval" and (args.responses or args.register_only):
        parser.error("Grounding options require grounding suite")
    if args.suite == "grounding" and bool(args.responses) == args.register_only:
        parser.error("Choose responses replay or explicit registration")
    if args.suite == "agent" and (not args.responses or args.register_only):
        parser.error("Agent reporting requires the original driver report")
    if args.suite == "quality" and (
        bool(args.responses) == args.register_only
        or args.register_only
        and (args.baseline or args.human_review)
    ):
        parser.error("Choose quality registration or original execution report")
    if args.suite not in {"agent", "quality"} and args.experiment_variable:
        parser.error("Experiment variables require agent or quality suite")
    if args.suite != "quality" and args.human_review:
        parser.error("Human review requires quality suite")
    args.dataset = args.dataset or ROOT / "eval" / (
        "m3_quality_regression.json" if args.suite == "quality" else f"{args.suite}_synthetic.json"
    )
    args.synthetic = True
    try:
        with log.step("run"):
            with log.step("config"):
                settings = load_settings(args.config)
                output_root = evaluation_output_root(settings.eval_output_dir)
            with log.step("evaluate"):
                operation = {
                    "retrieval": retrieval.evaluate,
                    "grounding": grounding.evaluate,
                    "agent": agent.evaluate,
                    "quality": quality.evaluate,
                }[args.suite]
                code = operation(
                    args,
                    settings=settings,
                    output_root=output_root,
                    stream=protocol_stream,
                    run_id=log.run_id,
                )
                if code:
                    raise LogFailure("EVALUATION_FAILED")
        return 0
    except ConfigError:
        return 2
    except KeyboardInterrupt:
        return 130
    except Exception:
        return 1


if __name__ == "__main__":
    raise SystemExit(run_isolated_cli(main, "evaluation"))
