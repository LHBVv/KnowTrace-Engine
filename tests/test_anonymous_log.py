"""Synthetic privacy sentinels and diagnostic failure boundaries; no models."""

import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kb_agent.observability.anonymous_log import LogFailure, RunLog
from kb_agent.worker import sample_retrieval


class AnonymousLogTests(unittest.TestCase):
    def test_schema_metrics_and_run_correlation(self):
        output = io.StringIO()
        with (
            redirect_stderr(output),
            patch("kb_agent.observability.anonymous_log.time.perf_counter", side_effect=[1, 1.25]),
        ):
            log = RunLog("qa")
            with log.step("retrieval") as metrics:
                metrics.count = 3
        started, completed = map(json.loads, output.getvalue().splitlines())
        self.assertEqual(
            set(started), {"schema_version", "timestamp", "run_id", "component", "stage", "outcome"}
        )
        self.assertEqual(completed["elapsed_ms"], 250)
        self.assertEqual(completed["count"], 3)
        self.assertRegex(started["run_id"], r"^[0-9a-f]{32}$")
        self.assertEqual(started["run_id"], completed["run_id"])
        self.assertEqual(started["outcome"], "started")
        self.assertEqual(completed["outcome"], "completed")

    def test_rejects_free_text_and_invalid_metrics_before_emitting(self):
        output = io.StringIO()
        log = RunLog("qa")
        cases = [
            (("synthetic-private", "completed"), {}),
            (("run", "synthetic-private"), {}),
            (("run", "failed"), {"error_code": "synthetic-private"}),
            (("run", "completed"), {"error_code": "RUN_FAILED"}),
            (("run", "completed"), {"count": True}),
            (("run", "completed"), {"count": -1}),
            (("run", "completed"), {"count": 2**53}),
            (("run", "completed"), {"elapsed_ms": float("nan")}),
            (("run", "completed"), {"elapsed_ms": "synthetic-private"}),
        ]
        with redirect_stderr(output):
            for args, kwargs in cases:
                with self.subTest(args=args, kwargs=kwargs), self.assertRaises(ValueError) as error:
                    log.emit(*args, **kwargs)
                self.assertNotIn("synthetic-private", str(error.exception))
            with self.assertRaises(TypeError):
                log.emit("run", "completed", message="synthetic-private")
        self.assertEqual(output.getvalue(), "")
        for value in ("synthetic-private", "a" * 32 + "\n", 1, False):
            with self.assertRaises(ValueError):
                RunLog("qa", run_id=value)

    def test_exception_text_is_never_serialized_and_interrupt_is_distinct(self):
        for error, expected in (
            (OSError("synthetic-private-path"), "GENERATION_FAILED"),
            (LogFailure("LLM_TIMEOUT"), "LLM_TIMEOUT"),
            (LogFailure("synthetic-private"), "GENERATION_FAILED"),
            (KeyboardInterrupt(), "INTERRUPTED"),
        ):
            output = io.StringIO()
            with redirect_stderr(output), self.assertRaises(type(error)):
                with RunLog("qa").step("generation"):
                    raise error
            self.assertNotIn("synthetic-private", output.getvalue())
            self.assertEqual(json.loads(output.getvalue().splitlines()[-1])["error_code"], expected)

    def test_broken_log_sink_does_not_change_success_or_original_failure(self):
        for failure in (OSError("synthetic-private"), ValueError("closed")):
            with patch.object(sys, "stderr") as sink:
                sink.write.side_effect = failure
                with RunLog("qa").step("run"):
                    pass
                original = RuntimeError("synthetic-original")
                with self.assertRaises(RuntimeError) as error:
                    with RunLog("qa").step("run"):
                        raise original
                self.assertIs(error.exception, original)

    def test_all_cli_argument_errors_omit_argument_values(self):
        for module in (sample_retrieval,):
            for args in (["--unknown", "synthetic-private"], ["--port", "synthetic-private"]):
                output = io.StringIO()
                with (
                    self.subTest(module=module.__name__, args=args),
                    patch.object(sys, "argv", ["synthetic-private-path", *args]),
                    redirect_stderr(output),
                    redirect_stdout(io.StringIO()),
                    self.assertRaises(SystemExit) as error,
                ):
                    module.main()
                self.assertEqual(error.exception.code, 2)
                self.assertNotIn("synthetic-private", output.getvalue())
                self.assertEqual(json.loads(output.getvalue())["error_code"], "ARGS_INVALID")


if __name__ == "__main__":
    unittest.main()
