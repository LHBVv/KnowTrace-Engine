"""Audit every locked package against known vulnerabilities (#55).

Reads uv.lock, so the packages of every platform, extra and dependency group are covered,
pins each one as name==version and runs pip-audit on exactly those versions: no resolution
and no install. The Chroma exceptions in ACCEPTED apply only to the reviewed release.
Active exceptions and their reasons are printed. The exit code is pip-audit's, nonzero
while any other known vulnerability remains.

Usage (with the locked `audit` group installed):
    python scripts/audit_dependencies.py [path/to/uv.lock]
pip-audit sends the package names and versions to the PyPI vulnerability service.
"""

import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

# Reasons for accepting these advisories for the embedded client in this specific release.
_IN_PROCESS = "; KnowTrace never starts a Chroma server, it uses the in-process client"
ACCEPTED: dict[str, str] = {
    # chromadb 1.5.9 has no fixed release for these (accepted on #55, 2026-10-30). All four are
    # in the Chroma HTTP server. Retrieval only creates PersistentClient/EphemeralClient on the
    # Rust bindings with embedding_function=None (vectors come from our own embedder).
    "GHSA-f4j7-r4q5-qw2c": "Chroma server: pre-auth code injection via /api/v2" + _IN_PROCESS,
    "GHSA-36p7-vc44-83pf": "Chroma server: authenticated code injection via /api/v2" + _IN_PROCESS,
    "GHSA-2wm9-hf6c-p5cr": "Chroma server: users reach other tenants' data" + _IN_PROCESS,
    "GHSA-xph7-9rjv-w5fr": "Chroma server: RBAC provider ignores the tenant" + _IN_PROCESS,
}


def audit_plan(lock_text: str) -> tuple[list[str], dict[str, str]]:
    """Return public release pins and the exceptions applicable to this exact lock.

    A local build such as torch 2.14.0+cu130 (Windows, #75) is audited as its public release:
    advisories name public versions, and PyPI does not know the local label.
    """
    pins = set()
    chroma_releases = set()
    for package in tomllib.loads(lock_text).get("package", []):
        source = package.get("source", {})
        if package["name"].lower() == "chromadb":
            # Include every platform and source before dropping local version labels for PyPI.
            chroma_releases.add((package.get("version"), source.get("registry")))
        if "version" in package and not {"virtual", "editable"} & set(source):
            pins.add(f"{package['name']}=={package['version'].split('+', 1)[0]}")
    reviewed = {("1.5.9", "https://pypi.org/simple")}
    return sorted(pins), ACCEPTED if chroma_releases == reviewed else {}


def audit_command(requirements: Path, accepted: dict[str, str]) -> list[str]:
    return [
        sys.executable,
        "-m",
        "pip_audit",
        "--requirement",
        str(requirements),
        "--no-deps",
        "--disable-pip",
        "--progress-spinner",
        "off",
        *(f"--ignore-vuln={advisory}" for advisory in sorted(accepted)),
    ]


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    lock = Path(args[0] if args else "uv.lock")
    pins, accepted = audit_plan(lock.read_text(encoding="utf-8"))
    for advisory, reason in sorted(accepted.items()):
        print(f"Accepted {advisory}: {reason}")
    with tempfile.TemporaryDirectory() as directory:
        requirements = Path(directory) / "locked-packages.txt"
        requirements.write_text("\n".join(pins) + "\n", encoding="utf-8", newline="\n")
        print(f"Auditing {len(pins)} locked packages.", flush=True)
        return subprocess.run(audit_command(requirements, accepted), check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
