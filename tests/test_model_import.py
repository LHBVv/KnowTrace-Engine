"""Synthetic asset verification and command bootstrap, never real model loaders."""

import io
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from cli_helpers import python_module

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def test_relocated_package_cli_works_from_unrelated_cwd(tmp_path):
    original = Path(__file__).resolve().parents[1] / "src" / "kb_agent"
    copied = tmp_path / "程序 路径" / "kb_agent"
    shutil.copytree(original, copied, ignore=shutil.ignore_patterns("__pycache__"))
    result = subprocess.run(
        python_module("kb_agent", "api", "--help", source_dir=copied.parent),
        cwd=tmp_path,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert b"--config" in result.stdout


@pytest.mark.parametrize(
    "command",
    ["api", "evaluate", "catalog", "import"],
)
def test_unified_help_is_offline_without_loading_models(command, tmp_path):
    result = subprocess.run(
        python_module("kb_agent", command, "--help"), cwd=tmp_path, capture_output=True, timeout=30
    )
    assert result.returncode == 0, result.stderr
    assert b"--help" in result.stdout


def test_cli_harness_uses_utf8_independently_of_python_environment(tmp_path):
    (tmp_path / "synthetic_encoding.py").write_text(
        "import sys\nprint(sys.flags.utf8_mode)\nprint(sys.stdout.encoding)\nprint('中文帮助')\n",
        encoding="utf-8",
    )
    env = {
        key: os.environ[key]
        for key in ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "USERPROFILE")
        if key in os.environ
    }
    env.update(PYTHONUTF8="0", PYTHONIOENCODING="ascii")
    result = subprocess.run(
        python_module("synthetic_encoding", source_dir=tmp_path),
        cwd=tmp_path,
        env=env,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.decode("utf-8").splitlines() == ["1", "utf-8", "中文帮助"]


def test_import_command_preserves_process_environment_and_working_directory(tmp_path, monkeypatch):
    from kb_agent.config import LocalSettings
    from kb_agent.ingestion import import_cli
    from kb_agent.storage.catalog import Catalog

    settings = LocalSettings(data_dir=tmp_path / "home")
    with Catalog(settings.data_dir, initialize=True):
        pass
    directory = Path.cwd()
    environment_name = "KNOWTRACE_TEST_IMPORT_CALLER_SENTINEL"
    monkeypatch.setenv(environment_name, "synthetic-caller-context")
    monkeypatch.setattr(import_cli, "load_settings", lambda path: settings)
    monkeypatch.setattr(import_cli, "create_embedding", lambda value: object())
    calls = []

    class Runner:
        def __init__(self, catalog, received, embedder):
            assert received == settings
            calls.append(catalog)

        def run(self, identifier):
            assert identifier == "a" * 32
            assert Path.cwd() == directory
            assert os.environ[environment_name] == "synthetic-caller-context"
            return {"state": "succeeded"}

    monkeypatch.setattr(import_cli, "ImportRunner", Runner)
    output = io.StringIO()
    assert (
        import_cli.main(
            ["run", "--data-dir", str(settings.data_dir), "--job-id", "a" * 32],
            protocol_stream=output,
        )
        == 0
    )
    assert calls and Path.cwd() == directory
    assert os.environ[environment_name] == "synthetic-caller-context"
    assert not (settings.data_dir / "storage/import-staging").exists()


def test_private_live_baseline_is_rejected_before_any_input_read(monkeypatch):
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts/run_business_baseline.py"
    spec = importlib.util.spec_from_file_location("retired_business_driver", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "load_inputs", lambda *a: pytest.fail("private input read"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "baseline",
            "--run",
            "--candidates",
            "unused",
            "--snapshot",
            "unused",
            "--freeze",
            "unused",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 2
