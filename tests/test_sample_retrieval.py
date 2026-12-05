"""自编检索的函数边界、兼容 CLI 输出与真实检索回归。"""

import io
import json
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kb_agent.config import LocalSettings
from kb_agent.grounding.qa_common import SCENARIOS
from kb_agent.retrieval.local_demo import sample_records
from kb_agent.worker import sample_retrieval as retrieval


def raw_evidence():
    record = sample_records()[0]
    return [{"source_id": record["source_id"], "text": record["text"]}]


class SampleRetrievalTests(unittest.TestCase):
    @pytest.mark.integration
    def test_real_retrieval_returns_chinese_sample_evidence(self):
        for scenario in ("delivery", "unknown"):
            with self.subTest(scenario=scenario):
                sources = retrieval.get_evidence(scenario)
                self.assertEqual(len(sources), 3)
                self.assertTrue(all(item["text"] and item["location"] for item in sources))
                self.assertTrue(any("虚构" in item["text"] for item in sources))

    def test_direct_retrieval_validates_evidence_and_preserves_log_correlation(self):
        settings = LocalSettings()
        diagnostic = io.StringIO()
        with (
            patch.object(retrieval, "retrieve_sample", return_value=raw_evidence()) as retrieve,
            redirect_stderr(diagnostic),
        ):
            evidence = retrieval.get_evidence("delivery", run_id="a" * 32, settings=settings)
        retrieve.assert_called_once_with("delivery", settings=settings)
        self.assertEqual(evidence[0]["id"], "E1")
        self.assertEqual(evidence[0]["text"], raw_evidence()[0]["text"])
        events = list(map(json.loads, diagnostic.getvalue().splitlines()))
        self.assertTrue(all(event["run_id"] == "a" * 32 for event in events))
        self.assertEqual(events[-2]["stage"], "evidence")
        self.assertEqual(events[-2]["count"], 1)

    def test_retrieval_failures_and_invalid_evidence_are_controlled(self):
        cases = [
            OSError("synthetic-private-detail"),
            RuntimeError("synthetic-private-detail"),
            "synthetic-private-detail",
            [{"source_id": "unknown", "text": "synthetic-private-detail"}],
        ]
        for case in cases:
            with self.subTest(kind=type(case).__name__):
                diagnostic = io.StringIO()
                with (
                    patch.object(
                        retrieval,
                        "retrieve_sample",
                        side_effect=case if isinstance(case, Exception) else None,
                        return_value=case,
                    ),
                    redirect_stderr(diagnostic),
                ):
                    with self.assertRaises(retrieval.QAError) as caught:
                        retrieval.get_evidence("delivery")
                self.assertNotIn("synthetic-private-detail", str(caught.exception))
                self.assertNotIn("synthetic-private-detail", diagnostic.getvalue())

    def test_sample_index_is_closed_after_search_success_or_failure(self):
        settings = LocalSettings()
        result = dict(metadata=dict(source_id="synthetic"), text="self-authored")
        for failure in (None, RuntimeError("synthetic")):
            with self.subTest(failure=failure):
                with patch("kb_agent.retrieval.local_demo.LocalIndex") as index_type:
                    index = index_type.return_value
                    index.search.side_effect = failure
                    index.search.return_value = [result]
                    if failure is None:
                        self.assertEqual(
                            retrieval.retrieve_sample("delivery", settings=settings),
                            [dict(source_id="synthetic", text="self-authored")],
                        )
                    else:
                        with self.assertRaises(RuntimeError):
                            retrieval.retrieve_sample("delivery", settings=settings)
                    index_type.assert_called_once_with(sample_records(), settings=settings)
                    index.search.assert_called_once_with(SCENARIOS["delivery"], 3)
                    index.close.assert_called_once_with()

    def test_worker_stdout_is_json_and_raw_diagnostics_are_suppressed(self):
        def retrieve(scenario, **kwargs):
            print("synthetic model diagnostic")
            print("synthetic model diagnostic", file=sys.stderr)
            return raw_evidence()

        out, err = io.StringIO(), io.StringIO()
        with (
            patch.object(sys, "argv", ["sample_retrieval.py"]),
            patch.object(retrieval, "retrieve_sample", side_effect=retrieve),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            self.assertEqual(retrieval.main(), 0)
        self.assertEqual(json.loads(out.getvalue()), raw_evidence())
        self.assertNotIn("synthetic", err.getvalue())
        events = [json.loads(line) for line in err.getvalue().splitlines()]
        self.assertEqual(events[-1]["outcome"], "completed")
        self.assertEqual(events[-2]["count"], 1)
        self.assertEqual(len({event["run_id"] for event in events}), 1)

    def test_worker_rejects_generation_and_external_inputs_before_loading_model(self):
        for args in (
            ["--send"],
            ["--files", "synthetic"],
            ["--query", "synthetic"],
            ["--scenario", "unknown-scenario"],
            ["--run-id", "synthetic-private-detail"],
        ):
            with (
                self.subTest(args=args),
                patch.object(sys, "argv", ["sample_retrieval.py", *args]),
                patch.object(retrieval, "retrieve_sample") as retrieve,
                redirect_stderr(io.StringIO()),
            ):
                with self.assertRaises(SystemExit) as caught:
                    retrieval.main()
                self.assertEqual(caught.exception.code, 2)
                retrieve.assert_not_called()

    def test_worker_exception_does_not_echo_original_error(self):
        out, err = io.StringIO(), io.StringIO()
        with (
            patch.object(sys, "argv", ["sample_retrieval.py"]),
            patch.object(
                retrieval, "retrieve_sample", side_effect=RuntimeError("synthetic-private-detail")
            ),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            self.assertEqual(retrieval.main(), 1)
        self.assertEqual(out.getvalue(), "")
        self.assertNotIn("synthetic-private-detail", err.getvalue())

    @unittest.skipUnless(sys.platform == "win32", "Windows UCRT buffering regression")
    def test_process_lifetime_suppresses_buffered_native_and_shutdown_output(self):
        script = r"""
import atexit
import ctypes
import os
import sys
sys.path.insert(0, sys.argv[1])
from kb_agent.worker import sample_retrieval as worker
crt = ctypes.CDLL("ucrtbase")
crt.__acrt_iob_func.argtypes = [ctypes.c_uint]
crt.__acrt_iob_func.restype = ctypes.c_void_p
crt.setvbuf.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
crt.fputs.argtypes = [ctypes.c_char_p, ctypes.c_void_p]
crt.fflush.argtypes = [ctypes.c_void_p]
crt.fflush(None)
buffers = [ctypes.create_string_buffer(4096) for _ in (1, 2)]
streams = [crt.__acrt_iob_func(fd) for fd in (1, 2)]
for stream, buffer in zip(streams, buffers):
    assert crt.setvbuf(stream, buffer, 0, len(buffer)) == 0

def native_output():
    for stream in streams:
        crt.fputs(b"synthetic-private-native-buffer\n", stream)

def shutdown():
    print("synthetic-private-shutdown")
    print("synthetic-private-shutdown", file=sys.stderr)
    os.write(1, b"synthetic-private-shutdown-fd1")
    os.write(2, b"synthetic-private-shutdown-fd2")
    native_output()
    crt.fflush(None)
atexit.register(shutdown)

def retrieve(scenario, **kwargs):
    print("synthetic-private-python")
    os.write(1, b"synthetic-private-fd1")
    os.write(2, b"synthetic-private-fd2")
    native_output()
    record = worker.sample_records()[0]
    return [{"source_id": record["source_id"], "text": record["text"]}]
worker.retrieve_sample = retrieve
sys.argv = ["sample_retrieval.py", "--run-id", "a" * 32]
result = worker.worker_entrypoint()
# Flush after main returned: temporary fd redirection would leak here.
crt.fflush(None)
raise SystemExit(result)
"""
        env = {
            key: os.environ[key]
            for key in ("PATH", "SYSTEMROOT", "USERPROFILE", "TEMP", "TMP")
            if key in os.environ
        }
        env["PYTHONUTF8"] = "1"
        process = subprocess.run(
            [sys.executable, "-B", "-c", script, str(Path(__file__).resolve().parents[1] / "src")],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
        )
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(json.loads(process.stdout), raw_evidence())
        self.assertNotIn("synthetic-private", process.stdout + process.stderr)
        events = [json.loads(line) for line in process.stderr.splitlines()]
        self.assertEqual(len(events), 4)
        self.assertTrue(all(event["run_id"] == "a" * 32 for event in events))
        self.assertEqual(events[-1]["outcome"], "completed")


if __name__ == "__main__":
    unittest.main()
