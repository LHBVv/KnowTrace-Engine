"""Content-free JSONL diagnostics: fixed vocabulary, no message or exception text."""

import argparse
import json
import os
import re
import sys
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import TextIO
from uuid import uuid4

# The first code is the default for unexpected errors at that boundary.
STAGES = {
    "importer": {"run": ("IMPORT_FAILED",)},
    "grpc": {"run": ("RUN_FAILED",), "config": ("CONFIG_INVALID",)},
    "qa": {
        "run": ("RUN_FAILED",),
        "config": ("CONFIG_INVALID",),
        "retrieval": ("RETRIEVAL_FAILED",),
        "payload": ("PAYLOAD_INVALID",),
        "generation": (
            "GENERATION_FAILED",
            "LLM_REQUEST_INVALID",
            "LLM_REQUEST_TOO_LARGE",
            "LLM_CONNECTION_FAILED",
            "LLM_TIMEOUT",
            "LLM_NOT_READY",
            "LLM_HTTP_ERROR",
            "LLM_RESPONSE_TOO_LARGE",
            "LLM_RESPONSE_INVALID",
            "LLM_CONTEXT_EXCEEDED",
            "LLM_TOKEN_BUDGET_EXCEEDED",
            "LLM_CANCELLED",
            "LLM_CONFIGURATION_REQUIRED",
            "LLM_AUTH_FAILED",
            "LLM_RATE_LIMITED",
            "LLM_TOOL_UNSUPPORTED",
        ),
        "citation": ("CITATION_INVALID",),
        "save": ("OUTPUT_WRITE_FAILED",),
        "display": ("DISPLAY_FAILED",),
    },
    "retrieval": {
        "run": ("RUN_FAILED",),
        "evidence": ("EVIDENCE_INVALID",),
    },
    "worker": {"run": ("RUN_FAILED",), "index_search": ("RETRIEVAL_FAILED",)},
    "parser": {
        "run": ("RUN_FAILED", "FILES_FAILED"),
        "config": ("CONFIG_INVALID",),
        "headers": ("HEADERS_INVALID",),
        "parse": ("PARSE_FAILED", "NO_TEXT"),
    },
    "demo": {
        "run": ("RUN_FAILED",),
        "config": ("CONFIG_INVALID",),
        "headers": ("HEADERS_INVALID",),
        "parse": ("PARSE_FAILED",),
        "index": ("INDEX_FAILED",),
        "search": ("SEARCH_FAILED",),
        "display": ("DISPLAY_FAILED",),
        "cleanup": ("CLEANUP_FAILED",),
    },
    "model_prepare": {
        "run": ("RUN_FAILED",),
        "config": ("CONFIG_INVALID",),
        "prepare": ("MODEL_PREPARE_FAILED",),
    },
    "evaluation": {
        "run": ("RUN_FAILED",),
        "config": ("CONFIG_INVALID",),
        "evaluate": ("EVALUATION_FAILED",),
    },
    "embedding_check": {
        "run": ("RUN_FAILED",),
        "config": ("CONFIG_INVALID",),
        "model": ("MODEL_LOAD_FAILED",),
        "check": ("EMBEDDING_CHECK_FAILED",),
    },
}
RUN_ID = re.compile(r"[0-9a-f]{32}\Z")


class LogFailure(Exception):
    """Only application-owned, enumerated codes may cross the diagnostic boundary."""

    def __init__(self, code: str):
        self.code = code
        super().__init__("Operation failed; see the controlled diagnostic code.")


class Step:
    count: int | None = None


class RunLog:
    def __init__(self, component: str, *, run_id: str | None = None, stream: TextIO | None = None):
        if component not in STAGES or (
            run_id is not None and (type(run_id) is not str or not RUN_ID.fullmatch(run_id))
        ):
            raise ValueError("Invalid diagnostic context")
        self.component = component
        self.run_id = run_id if run_id is not None else uuid4().hex
        self._stream = stream

    def emit(
        self,
        stage: str,
        outcome: str,
        *,
        elapsed_ms: int | None = None,
        count: int | None = None,
        error_code: str | None = None,
    ) -> None:
        codes = STAGES[self.component].get(stage)
        if stage == "arguments":
            codes = ("ARGS_INVALID",)
        elif stage == "bootstrap":
            codes = ("BOOTSTRAP_FAILED",)
        if not codes or outcome not in ("started", "completed", "failed"):
            raise ValueError("Invalid diagnostic event")
        if (outcome == "failed" and error_code not in (*codes, "INTERRUPTED")) or (
            outcome != "failed" and error_code is not None
        ):
            raise ValueError("Invalid diagnostic code")
        for value in (elapsed_ms, count):
            if value is not None and (type(value) is not int or not 0 <= value <= 2**53 - 1):
                raise ValueError("Invalid diagnostic metric")
        record = {
            "schema_version": 1,
            "timestamp": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "run_id": self.run_id,
            "component": self.component,
            "stage": stage,
            "outcome": outcome,
        }
        record.update(
            (key, value)
            for key, value in (
                ("elapsed_ms", elapsed_ms),
                ("count", count),
                ("error_code", error_code),
            )
            if value is not None
        )
        try:
            # Resolve stderr when emitting, not at import; never configure root logging.
            stream = self._stream if self._stream is not None else sys.stderr
            stream.write(json.dumps(record, ensure_ascii=True) + "\n")
            stream.flush()
        except (OSError, ValueError):
            # A closed/broken diagnostic stream must not change the business result.
            pass

    @contextmanager
    def step(self, stage: str):
        # #23: the same step is a span when tracing is on (a no-op otherwise).
        from kb_agent.observability import tracing

        with tracing.span(
            f"{self.component}.{stage}",
            run_id=self.run_id,
            component=self.component,
            stage=stage,
        ) as current:
            self.emit(stage, "started")
            started = time.perf_counter()
            metrics = Step()
            try:
                yield metrics
            except BaseException as exc:
                codes = STAGES[self.component][stage]
                code = exc.code if isinstance(exc, LogFailure) and exc.code in codes else codes[0]
                if isinstance(exc, KeyboardInterrupt):
                    code = "INTERRUPTED"
                tracing.fail(current, code)
                self.emit(
                    stage,
                    "failed",
                    elapsed_ms=int((time.perf_counter() - started) * 1000),
                    error_code=code,
                )
                raise
            else:
                tracing.annotate(current, evidence_count=metrics.count)
                self.emit(
                    stage,
                    "completed",
                    elapsed_ms=int((time.perf_counter() - started) * 1000),
                    count=metrics.count,
                )


class LogArgumentParser(argparse.ArgumentParser):
    def __init__(self, *, log: RunLog, **kwargs):
        super().__init__(**kwargs)
        self.log = log

    def error(self, message):
        # argparse's message can contain paths, pasted queries and credential values.
        self.log.emit("arguments", "failed", error_code="ARGS_INVALID")
        self.exit(2)


def run_isolated_cli(main, component: str) -> int:
    """Process-only entry: silence dependency output for the entire process lifetime.

    Only the CLI's explicit writers retain the original pipes. Never call this from
    a host app: native fd 1/2 and default Python streams stay muted until process exit,
    including native buffered output and dependency shutdown callbacks.
    """
    try:
        sys.stdout.flush()
        sys.stderr.flush()
        with (
            os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1) as protocol,
            os.fdopen(os.dup(2), "w", encoding="utf-8", buffering=1) as diagnostics,
        ):
            sink = open(os.devnull, "w", encoding="utf-8")
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
            sys.stdout = sys.stderr = sink
            return main(diagnostic_stream=diagnostics, protocol_stream=protocol)
    except KeyboardInterrupt:
        return 130
    except Exception:
        RunLog(component).emit("bootstrap", "failed", error_code="BOOTSTRAP_FAILED")
        return 1
