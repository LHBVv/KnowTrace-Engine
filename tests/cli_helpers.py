"""Subprocess harness for testing ordinary CLI entry points from any directory."""

import sys
from pathlib import Path

SOURCE_DIR = Path(__file__).resolve().parents[1] / "src"


def python_module(module, *args, source_dir=None):
    return [
        sys.executable,
        "-I",
        "-X",
        "utf8",
        "-B",
        "-c",
        "import runpy,sys;sys.path.insert(0,sys.argv.pop(1));"
        f"runpy.run_module({module!r},run_name='__main__')",
        str(SOURCE_DIR if source_dir is None else source_dir),
        *map(str, args),
    ]
