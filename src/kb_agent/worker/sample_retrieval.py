"""固定自编场景的检索与兼容 CLI；不调用生成服务。"""

import argparse
import json
import os
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import TextIO

from kb_agent.config import ConfigError, LocalSettings, load_settings
from kb_agent.grounding.qa_common import SCENARIOS, QAError, validate_evidence
from kb_agent.observability.anonymous_log import (
    RUN_ID,
    LogArgumentParser,
    RunLog,
    run_isolated_cli,
)
from kb_agent.retrieval.local_demo import sample_records


def retrieve_sample(scenario: str, *, settings: LocalSettings | None = None) -> list[dict]:
    from kb_agent.retrieval.local_demo import LocalIndex

    index = LocalIndex(sample_records(), settings=settings)
    try:
        results = index.search(SCENARIOS[scenario], 3)
        return [
            {"source_id": item["metadata"]["source_id"], "text": item["text"]} for item in results
        ]
    finally:
        index.close()


def get_evidence(
    scenario: str, *, run_id: str | None = None, settings: LocalSettings | None = None
) -> list[dict]:
    settings = settings or load_settings()
    log = RunLog("retrieval", run_id=run_id)
    try:
        with log.step("run"):
            with RunLog("worker", run_id=log.run_id).step("index_search"):
                results = retrieve_sample(scenario, settings=settings)
            with log.step("evidence") as metrics:
                evidence = validate_evidence(results)
                metrics.count = len(evidence)
            return evidence
    except Exception:
        raise QAError("本地检索或证据校验失败；请查看匿名日志中的错误码，未发送外部请求") from None


def main(*, diagnostic_stream: TextIO | None = None, protocol_stream: TextIO | None = None) -> int:
    log = RunLog("worker", stream=diagnostic_stream)
    parser = LogArgumentParser(log=log, description=__doc__)
    parser.add_argument("--scenario", choices=SCENARIOS, default="delivery")
    parser.add_argument("--run-id", help=argparse.SUPPRESS)
    parser.add_argument("--bge-model-dir", type=Path, help=argparse.SUPPRESS)
    # Help belongs to stdout, before any model library is imported.
    with redirect_stdout(protocol_stream if protocol_stream is not None else sys.stdout):
        args = parser.parse_args()
    if args.run_id is not None:
        if not RUN_ID.fullmatch(args.run_id):
            parser.error("invalid run id")
        log = RunLog("worker", run_id=args.run_id, stream=diagnostic_stream)
    try:
        if args.bge_model_dir is not None and not args.bge_model_dir.is_absolute():
            raise ValueError
        settings = (
            LocalSettings(bge_model_dir=args.bge_model_dir)
            if args.bge_model_dir is not None
            else load_settings()
        )
    except (ValueError, ConfigError):
        parser.error("invalid local BGE path")
    try:
        with log.step("run"):
            with log.step("index_search") as metrics:
                with (
                    open(os.devnull, "w", encoding="utf-8") as sink,
                    redirect_stdout(sink),
                    redirect_stderr(sink),
                ):
                    results = retrieve_sample(args.scenario, settings=settings)
                metrics.count = len(results)
            print(json.dumps(results, ensure_ascii=False), file=protocol_stream, flush=True)
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception:
        return 1


def worker_entrypoint() -> int:
    return run_isolated_cli(main, "worker")


if __name__ == "__main__":
    raise SystemExit(worker_entrypoint())
