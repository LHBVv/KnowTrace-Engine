"""Check Git index blobs without opening working-tree data or credential files."""

import argparse
import hashlib
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

MAX_BYTES = 1024 * 1024
# Reviewed public binary assets are allowed only at exact paths with pinned hashes.
PUBLIC_BRAND_ICON = "src/kb_agent/web/knowtrace.ico"
PUBLIC_BRAND_ICON_SHA256 = "6c6cebc5ae84f9154209d870afcf2bbe7661e7db0a17850e0102f461199cd078"
PUBLIC_README_SCREENSHOTS = {
    "assets/readme-answer.jpg": "caad1ed32c925f877007213ab6551f9be5ab48aca1def7352ee1df9679086d65",
    "assets/readme-partial.jpg": "5dcbd16a9617e34c8558301415691681601106f6121f682de1d9bdccc4e92ad4",
}
# One MIT-licensed public vocabulary, pinned to the reviewed upstream release.
# Other blobs retain the 1 MiB limit; this path requires this exact content hash.
PUBLIC_VOCABULARY = "src/kb_agent/llm/assets/deepseek_v41_1017/tokenizer.json"
PUBLIC_VOCABULARY_BYTES = 6367257
PUBLIC_VOCABULARY_SHA256 = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"
PRIVATE_ROOTS = {"data", "output", ".cache", "storage", "chroma", "tmp", "scratch"}
PRIVATE_PARTS = {
    "data",
    "output",
    "chroma",
    "tmp",
    "scratch",
    ".git",
    ".cache",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
}
# Working rules, roadmap, handoff and developer notes stay on this machine; README is the
# only document that enters the repository.
LOCAL_ONLY_DOCUMENTS = {
    "agents.md",
    "claude.md",
    "claude.local.md",
    "development.md",
    "handoff.md",
    "project_learning.local.md",
    "roadmap.md",
    "textbook_ai.local.md",
    "textbook_go.local.md",
}
LOCAL_ONLY_DIRECTORIES = {"textbooks"}
BLOCKED_SUFFIXES = {
    ".pdf",
    ".doc",
    ".docx",
    ".docm",
    ".ppt",
    ".pptx",
    ".pptm",
    ".xls",
    ".xlsx",
    ".xlsm",
    ".xlsb",
    ".csv",
    ".tsv",
    ".rtf",
    ".odt",
    ".ods",
    ".odp",
    ".vsd",
    ".vsdx",
    ".txt",
    ".db",
    ".sqlite",
    ".sqlite3",
    ".mdb",
    ".accdb",
    ".duckdb",
    ".parquet",
    ".zip",
    ".7z",
    ".rar",
    ".tar",
    ".gz",
    ".bz2",
    ".xz",
    ".tgz",
    ".gguf",
    ".safetensors",
    ".onnx",
    ".pt",
    ".pth",
    ".bin",
    ".exe",
    ".dll",
    ".pyc",
    ".key",
    ".pem",
    ".p12",
    ".pfx",
    ".jks",
    ".keystore",
}
DB_SIDECARS = tuple(
    suffix + ending
    for suffix in (".db", ".sqlite", ".sqlite3")
    for ending in ("-wal", "-shm", "-journal")
)
PLACEHOLDERS = {
    "sk-your-siliconflow-key",
    "sk-your-deepseek-key",
    "test-key",
    "test-model",
    "secret-key",
    "synthetic-secret",
    "synthetic-password",
    "your-api-key",
    "your_api_key",
    "your-key",
    "replace-me",
    "replace_me",
    "changeme",
    "your_siliconflow_api_key",
}
TOKEN_PATTERNS = (
    re.compile(
        r"-----BEGIN (?:(?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY|PGP PRIVATE KEY BLOCK)-----"
    ),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{30,}\b"),
    re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{20,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._-]{24,}\b", re.IGNORECASE),
)
# Only reviewed non-secret fields with these exact fixed values are exempt.
# This is intentionally not a general allowance for credential environment names.
SAFE_CONFIG_ASSIGNMENTS = {
    "input_tokens_source": {
        "server_tokenizer",
        "utf8_upper_bound",
        "profile_tokenizer_with_margin",
    },
    "llm_max_tokens_field": {"max_tokens", "max_completion_tokens"},
    "llm_api_key_env": {"KNOWTRACE_LLM_API_KEY"},
    "network_api_key_env": {"KNOWTRACE_LLM_API_KEY"},
}
ASSIGNMENT = re.compile(
    r"""(?ix)
    ["']?\b(?P<field>(?!TOKENIZER\b)[A-Z0-9_]*(?:API[_-]?KEY|SECRET|PASSWORD|TOKEN)
    [A-Z0-9_]*)["']?\s*[:=]\s*["'](?P<value>[^"'\r\n]{8,})["']
    """
)
ENV_ASSIGNMENT = re.compile(
    r"(?im)^\s*(?P<field>(?!TOKENIZER\b)[A-Z0-9_]*(?:API_KEY|SECRET|PASSWORD|TOKEN)"
    r"[A-Z0-9_]*)\s*=\s*(?P<value>[^\s#\r\n]{8,})\s*(?:#.*)?$"
)


class GuardError(Exception):
    """An internal error whose details must not reach logs."""


@dataclass(frozen=True)
class Entry:
    path: str
    mode: str
    oid: str
    stage: int = 0


def git(root: Path, *args: str) -> bytes:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=root,
            capture_output=True,
            check=False,
        )
    except OSError:
        raise GuardError from None
    if result.returncode:
        raise GuardError
    return result.stdout


def entries(root: Path, all_tracked: bool) -> list[Entry]:
    changed = None
    if not all_tracked:
        changed = set(
            git(
                root,
                "diff",
                "--cached",
                "--name-only",
                "--no-renames",
                "--no-ext-diff",
                "--no-textconv",
                "--diff-filter=ACMRTU",
                "-z",
            ).split(b"\0")
        )
    result = []
    for record in git(root, "ls-files", "--stage", "-z").split(b"\0"):
        if not record:
            continue
        try:
            metadata, path = record.split(b"\t", 1)
            mode, oid, stage = metadata.decode("ascii").split()
            if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", oid):
                raise ValueError
            entry = Entry(path.decode("utf-8", errors="surrogateescape"), mode, oid, int(stage))
        except (ValueError, UnicodeError):
            raise GuardError from None
        if changed is None or path in changed:
            result.append(entry)
    return result


def path_rule(path: str) -> str | None:
    normalized = path.replace("\\", "/").casefold()
    parts = normalized.split("/")
    if (
        any(p in {"", ".", ".."} or p.endswith((".", " ")) for p in parts)
        or ":" in normalized
        or any(ord(c) < 32 or 0xD800 <= ord(c) <= 0xDFFF for c in normalized)
    ):
        return "unsafe-path"
    if parts[0] in PRIVATE_ROOTS or any(p in PRIVATE_PARTS for p in parts):
        return "private-directory"
    name = parts[-1]
    if len(parts) == 1 and name in LOCAL_ONLY_DOCUMENTS:
        return "local-only-document"
    if len(parts) > 1 and parts[0].lower() in LOCAL_ONLY_DIRECTORIES:
        return "local-only-document"
    if any(p == ".env" or p.startswith(".env.") for p in parts) and path != ".env.example":
        return "credential-file"
    if name in {
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        ".netrc",
        "_netrc",
        ".envrc",
        ".npmrc",
        ".pypirc",
    } or (
        Path(name).stem in {"credentials", "secrets"}
        and Path(name).suffix in {".json", ".yaml", ".yml", ".toml", ".ini"}
    ):
        return "credential-file"
    if Path(name).suffix in BLOCKED_SUFFIXES or name.endswith(DB_SIDECARS):
        return "blocked-format"
    return None


def content_rule(raw: bytes, path: str) -> str | None:
    if path in PUBLIC_README_SCREENSHOTS:
        return (
            None
            if hashlib.sha256(raw).hexdigest() == PUBLIC_README_SCREENSHOTS[path]
            else "unreviewed-readme-screenshot"
        )
    if path == PUBLIC_VOCABULARY:
        return (
            None
            if hashlib.sha256(raw).hexdigest() == PUBLIC_VOCABULARY_SHA256
            else "unreviewed-tokenizer-asset"
        )
    if path == PUBLIC_BRAND_ICON:
        return (
            None
            if hashlib.sha256(raw).hexdigest() == PUBLIC_BRAND_ICON_SHA256
            else "unreviewed-brand-icon"
        )
    if b"\0" in raw or raw.startswith((b"%PDF-", b"PK\x03\x04")):
        return "binary-or-document-content"
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeError:
        return "non-utf8-content"
    if any(
        match.group(0).casefold() not in PLACEHOLDERS
        for pattern in TOKEN_PATTERNS
        for match in pattern.finditer(text)
    ):
        return "suspected-credential"
    # Unquoted dotenv values have different syntax from Python expressions.
    patterns = (ASSIGNMENT, ENV_ASSIGNMENT) if path == ".env.example" else (ASSIGNMENT,)
    for pattern in patterns:
        for match in pattern.finditer(text):
            value = match.group("value").strip("\"'")
            field = match.group("field").casefold()
            if value in SAFE_CONFIG_ASSIGNMENTS.get(field, set()):
                continue
            if value.casefold() not in PLACEHOLDERS:
                return "suspected-credential"
    return None


def inspect(root: Path, selected: list[Entry]) -> list[tuple[int, str]]:
    violations = []
    for ordinal, entry in enumerate(selected, 1):
        rule = path_rule(entry.path)
        if rule is None and entry.stage != 0:
            rule = "unmerged-index"
        if rule is None and entry.mode not in {"100644", "100755"}:
            rule = "non-regular-file"
        if rule is None:
            try:
                size = int(git(root, "cat-file", "-s", entry.oid))
            except ValueError:
                raise GuardError from None
            if size < 0:
                raise GuardError
            maximum = PUBLIC_VOCABULARY_BYTES if entry.path == PUBLIC_VOCABULARY else MAX_BYTES
            if size > maximum:
                rule = "oversized-blob"
            else:
                raw = git(root, "cat-file", "blob", entry.oid)
                if len(raw) != size:
                    raise GuardError
                rule = content_rule(raw, entry.path)
        if rule:
            violations.append((ordinal, rule))
    return violations


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument(
        "--staged", action="store_true", help="check staged additions/changes (default)"
    )
    scope.add_argument("--all", action="store_true", help="check every tracked index entry, for CI")
    args = parser.parse_args(argv)
    try:
        # Git operates relative to the caller's repository; no filesystem walk or source-file open.
        root = Path(git(Path.cwd(), "rev-parse", "--show-toplevel").decode("utf-8").rstrip("\r\n"))
        selected = entries(root, args.all)
        violations = inspect(root, selected)
    except (GuardError, OSError, UnicodeError):
        print("Repository guard failed: index could not be checked; no content was printed.")
        return 2
    for ordinal, rule in violations:
        print(f"Blocked index entry #{ordinal}: {rule}")
    print(f"Repository guard: {len(selected)} entries checked, {len(violations)} blocked.")
    return int(bool(violations))


if __name__ == "__main__":
    raise SystemExit(main())
