"""Dependency audit wrapper: lockfile parsing and the pip-audit call, without network."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_dependencies as audit

LOCK = """
version = 1

[[package]]
name = "pillow"
version = "13.0.0"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "numpy"
version = "2.5.3"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "numpy"
version = "2.5.3"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "torch"
version = "2.14.0"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "torch"
version = "2.13.1"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "torch"
version = "2.14.0+cu130"
source = { registry = "https://download.pytorch.org/whl/cu130" }

[[package]]
name = "torch"
version = "2.13.1+cu128"
source = { registry = "https://download.pytorch.org/whl/cu128" }

[[package]]
name = "kb-rag-spike"
version = "0.1.0"
source = { virtual = "." }

[[package]]
name = "local-helper"
version = "0.0.1"
source = { editable = "helper" }
"""


def test_every_locked_version_is_pinned_once_and_the_project_is_left_out():
    # The CUDA builds' local labels are dropped: each is audited as its public release.
    pins, accepted = audit.audit_plan(LOCK)
    assert not accepted
    assert pins == [
        "numpy==2.5.3",
        "pillow==13.0.0",
        "torch==2.13.1",
        "torch==2.14.0",
    ]


@pytest.mark.parametrize(
    ("versions", "reviewed"),
    [
        (["1.5.9"], True),
        (["1.5.9", "1.5.9"], True),
        ([], False),
        (["1.5.8"], False),
        (["1.5.10"], False),
        (["1.5.9", "1.5.10"], False),
        (["1.5.9+vendor"], False),
        (["1.5.9", "1.5.9+vendor"], False),
    ],
)
def test_audit_reports_and_passes_only_applicable_exceptions(tmp_path, capsys, versions, reviewed):
    lock = tmp_path / "uv.lock"
    packages = "".join(
        f'\n[[package]]\nname = "chromadb"\nversion = "{version}"\n'
        'source = { registry = "https://pypi.org/simple" }\n'
        for version in versions
    )
    lock.write_text(LOCK + packages, encoding="utf-8")
    seen = {}

    def run(command, check):
        requirements = Path(command[command.index("--requirement") + 1])
        seen.update(command=command, pins=requirements.read_text(encoding="utf-8").split())
        return SimpleNamespace(returncode=1)

    with patch.object(audit.subprocess, "run", side_effect=run):
        assert audit.main([str(lock)]) == 1
    base_pins, _ = audit.audit_plan(LOCK)
    chroma_pins = {f"chromadb=={v.split('+', 1)[0]}" for v in versions}
    assert seen["pins"] == sorted(set(base_pins) | chroma_pins)
    accepted = audit.ACCEPTED if reviewed else {}
    assert [arg for arg in seen["command"] if arg.startswith("--ignore-vuln")] == [
        f"--ignore-vuln={advisory}" for advisory in sorted(accepted)
    ]
    assert {"--no-deps", "--disable-pip"} <= set(seen["command"])
    output = capsys.readouterr().out
    assert output.splitlines() == [
        *(f"Accepted {advisory}: {reason}" for advisory, reason in sorted(accepted.items())),
        f"Auditing {len(seen['pins'])} locked packages.",
    ]


def test_chroma_from_another_source_has_no_exceptions():
    _, accepted = audit.audit_plan("""
        [[package]]
        name = "chromadb"
        version = "1.5.9"
        source = { registry = "https://other.example/simple" }
        """)
    assert not accepted
