"""BGE configuration and CLI boundaries with synthetic fixtures and fake model APIs."""

import builtins
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.config import BGE_MODEL_DIR, load_settings
from kb_agent.retrieval import local_demo as demo
from kb_agent.worker import sample_retrieval as worker


class BGEConfigTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="synthetic-bge-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = self.root / "local.toml"
        self.config.write_text('bge_model_dir = "synthetic-model"\n', encoding="utf-8")
        self.settings = load_settings(self.config)

    def invoke(self, module, args):
        out, err = io.StringIO(), io.StringIO()
        with (
            patch.object(sys, "argv", ["synthetic", *map(str, args)]),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            try:
                code = module.main()
            except SystemExit as exc:
                code = exc.code
        self.assertNotIn(str(self.root), err.getvalue())
        self.assertNotIn("SYNTHETIC-PRIVATE", err.getvalue())
        return code, out.getvalue(), [json.loads(line) for line in err.getvalue().splitlines()]

    def run_script(self, script, *, input_text=None):
        env = {
            k: os.environ[k]
            for k in ("PATH", "SYSTEMROOT", "USERPROFILE", "TEMP", "TMP")
            if k in os.environ
        }
        env["PYTHONUTF8"] = "1"
        return subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                script,
                str(Path(__file__).resolve().parents[1] / "src"),
                str(self.config),
            ],
            cwd=self.root,
            env=env,
            input=input_text,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
        )

    def test_bge_default_and_relative_config_do_not_probe_or_create_directory(self):
        self.assertEqual(load_settings().bge_model_dir, BGE_MODEL_DIR)
        self.assertEqual(demo.MODEL_DIR, BGE_MODEL_DIR)
        with patch.object(Path, "is_file") as exists, patch.object(Path, "mkdir") as mkdir:
            settings = load_settings(self.config)
        self.assertEqual(settings.bge_model_dir, self.root / "synthetic-model")
        exists.assert_not_called()
        mkdir.assert_not_called()

    def test_imports_and_sample_entry_do_not_change_process_configuration(self):
        script = r"""
import importlib.abc, io, json, os, sys
from pathlib import Path
from contextlib import redirect_stderr
from unittest.mock import patch
class NoModel(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch','numpy','chromadb','sentence_transformers','huggingface_hub'}:
            raise AssertionError('model dependency imported')
def guard(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes)):
        name = Path(os.fsdecode(args[0])).name.casefold()
        if name == '.env' or name.startswith('.env.'):
            raise AssertionError('credential file access')
    if event in {'socket.connect','socket.getaddrinfo','socket.sendto'}:
        raise AssertionError('network access')
sys.addaudithook(guard)
def no_hook(*args): raise AssertionError('import or QA installed offline hook')
sys.addaudithook = no_hook
sys.meta_path.insert(0, NoModel())
keys = ('HF_HOME','HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','TOKENIZERS_PARALLELISM','HF_HUB_DISABLE_TELEMETRY')
before = {k: os.environ.get(k) for k in keys}
sys.path.insert(0, sys.argv[1])
from kb_agent.retrieval import local_demo
from kb_agent.worker import sample_retrieval
from kb_agent.config import load_settings
record = local_demo.sample_records()[0]
response = [{'source_id':record['source_id'],'text':record['text']}]
with patch('kb_agent.worker.sample_retrieval.retrieve_sample', return_value=response), redirect_stderr(io.StringIO()):
    assert sample_retrieval.get_evidence('delivery', settings=load_settings(Path(sys.argv[2])))
assert before == {k: os.environ.get(k) for k in keys}
print('import and parent isolation passed')
"""
        result = self.run_script(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "import and parent isolation passed")

    def test_loader_uses_configured_path_cpu_local_only_and_no_token(self):
        self.settings.bge_model_dir.mkdir()
        (self.settings.bge_model_dir / "model.safetensors").write_bytes(b"synthetic")
        torch = SimpleNamespace(set_num_threads=MagicMock())
        factory = MagicMock()
        with (
            patch.dict(
                sys.modules,
                {
                    "torch": torch,
                    "sentence_transformers": SimpleNamespace(SentenceTransformer=factory),
                },
            ),
            patch.object(demo, "configure_offline") as offline,
        ):
            model = demo.load_embedding(self.settings)
        self.assertIs(model, factory.return_value)
        factory.assert_called_once_with(
            str(self.settings.bge_model_dir),
            device="cpu",
            local_files_only=True,
            trust_remote_code=False,
            token=False,
        )
        torch.set_num_threads.assert_not_called()
        offline.assert_called_once()

    def test_missing_model_stops_before_loading_dependencies_or_installing_hook(self):
        # Block only the model runtime: stdlib modules may import lazily (pathlib does on
        # some 3.12 releases), and those imports are not what this test is about.
        original = builtins.__import__
        blocked = {"sentence_transformers", "transformers", "torch", "huggingface_hub"}

        def checked(name, *args, **kwargs):
            if name.split(".")[0] in blocked:
                raise AssertionError("no dependency import")
            return original(name, *args, **kwargs)

        with (
            patch.object(demo, "configure_offline") as offline,
            patch("builtins.__import__", side_effect=checked),
        ):
            with self.assertRaises(demo.DemoError):
                demo.load_embedding(self.settings)
        offline.assert_not_called()

    def test_invalid_config_precedes_files_headers_and_model(self):
        self.config.write_text(
            "bge_model_dir = '\\\\synthetic.invalid\\SYNTHETIC-PRIVATE'", encoding="utf-8"
        )
        with (
            patch.object(demo, "configure_offline") as offline,
            patch.object(demo, "read_header_config") as headers,
            patch.object(demo, "LocalIndex") as index,
        ):
            for module, args in (
                (
                    demo,
                    [
                        "--files",
                        self.root / "synthetic.xlsx",
                        "--xlsx-headers",
                        self.root / "headers.json",
                    ],
                ),
            ):
                code, _, events = self.invoke(module, [*args, "--config", self.config])
                self.assertEqual(code, 2)
                self.assertEqual(events[-2]["error_code"], "CONFIG_INVALID")
        for operation in (offline, headers, index):
            operation.assert_not_called()

    def test_sample_entry_passes_settings_directly(self):
        record = demo.sample_records()[0]
        raw = [{"source_id": record["source_id"], "text": record["text"]}]
        with (
            patch.object(worker, "retrieve_sample", return_value=raw) as retrieve,
            redirect_stderr(io.StringIO()) as error,
        ):
            worker.get_evidence("delivery", settings=self.settings)
        retrieve.assert_called_once_with("delivery", settings=self.settings)
        self.assertNotIn("SYNTHETIC-PRIVATE", error.getvalue())

    def test_worker_validates_path_then_passes_settings_into_local_index(self):
        with patch.object(worker, "retrieve_sample", return_value=[]) as retrieve:
            code, _, _ = self.invoke(worker, ["--bge-model-dir", self.settings.bge_model_dir])
        self.assertEqual(code, 0)
        self.assertEqual(
            retrieve.call_args.kwargs["settings"].bge_model_dir, self.settings.bge_model_dir
        )
        with patch.object(demo, "LocalIndex") as index:
            index.return_value.search.return_value = []
            worker.retrieve_sample("delivery", settings=self.settings)
        self.assertIs(index.call_args.kwargs["settings"], self.settings)
        index.return_value.close.assert_called_once()
        for path in (
            "relative",
            r"\\synthetic.invalid\share",
            "C:/NUL",
            "https://synthetic.invalid",
        ):
            with patch.object(worker, "retrieve_sample") as retrieve:
                code, _, events = self.invoke(worker, ["--bge-model-dir", path])
            self.assertEqual(code, 2)
            self.assertEqual(events[-1]["error_code"], "ARGS_INVALID")
            retrieve.assert_not_called()

    def test_demo_propagates_settings_and_parser_limit_blocks_before_index(self):
        with patch.object(demo, "configure_offline"), patch.object(demo, "LocalIndex") as index:
            index.return_value.chunks = []
            code, _, _ = self.invoke(demo, ["--sample", "--summary-only", "--config", self.config])
        self.assertEqual(code, 0)
        self.assertEqual(
            index.call_args.kwargs["settings"].bge_model_dir, self.settings.bge_model_dir
        )
        index.return_value.close.assert_called_once()
        self.config.write_text("max_file_bytes = 1", encoding="utf-8")
        source = self.root / "synthetic.txt"
        source.write_text("synthetic contents", encoding="utf-8")
        with patch.object(demo, "configure_offline"), patch.object(demo, "LocalIndex") as index:
            code, _, events = self.invoke(
                demo, ["--files", source, "--summary-only", "--config", self.config]
            )
        self.assertEqual(code, 1)
        self.assertEqual(events[-2]["error_code"], "PARSE_FAILED")
        index.assert_not_called()

    def test_demo_cleanup_runs_on_query_failure_eof_and_interrupt(self):
        for mode in ("failure", "eof", "interrupt"):
            with (
                patch.object(demo, "configure_offline"),
                patch.object(demo, "LocalIndex") as index,
                patch(
                    "builtins.input",
                    side_effect=EOFError() if mode == "eof" else KeyboardInterrupt(),
                ),
            ):
                index.return_value.chunks = []
                index.return_value.search.side_effect = RuntimeError("SYNTHETIC-PRIVATE")
                args = ["--sample", "--query", "synthetic"] if mode == "failure" else ["--sample"]
                code, _, events = self.invoke(demo, args)
            self.assertEqual(code, 1 if mode == "failure" else 0)
            index.return_value.close.assert_called_once()
            self.assertTrue(
                any(e["stage"] == "cleanup" and e["outcome"] == "completed" for e in events)
            )

    def test_interactive_pipe_keeps_prompt_results_and_suppresses_dependency_output(self):
        script = r"""
import atexit, os, sys
sys.path.insert(0, sys.argv[1])
from kb_agent.retrieval import local_demo as demo
from kb_agent.observability.anonymous_log import run_isolated_cli
class Index:
    chunks = []
    def __init__(self, records, *, settings): pass
    def search(self, query, top_k):
        print('SYNTHETIC-DIAGNOSTIC')
        os.write(2, b'SYNTHETIC-DIAGNOSTIC')
        if not query: raise demo.DemoError('请输入问题')
        return [{'text':'SYNTHETIC-BODY','metadata':{'source':'synthetic','location':'one','chunk':1,'source_path':'synthetic'},'distance':0.1}]
    def close(self): pass
def shutdown():
    print('SYNTHETIC-DIAGNOSTIC', file=sys.stderr)
    os.write(1, b'SYNTHETIC-DIAGNOSTIC')
atexit.register(shutdown)
demo.LocalIndex = Index
sys.argv = ['local_demo.py','--sample','--config',sys.argv[2]]
raise SystemExit(run_isolated_cli(demo.main, 'demo'))
"""
        result = self.run_script(script, input_text="\nSYNTHETIC-QUERY\n/quit\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("问题>"), 3)
        self.assertIn("请输入问题", result.stdout)
        self.assertIn("SYNTHETIC-BODY", result.stdout)
        self.assertNotIn("SYNTHETIC-DIAGNOSTIC", result.stdout + result.stderr)
        self.assertNotIn("SYNTHETIC-QUERY", result.stderr)
        self.assertNotIn("SYNTHETIC-BODY", result.stderr)
        events = [json.loads(line) for line in result.stderr.splitlines()]
        self.assertEqual(events[-1]["outcome"], "completed")
        self.assertTrue(any(e.get("error_code") == "SEARCH_FAILED" for e in events))


if __name__ == "__main__":
    unittest.main()
