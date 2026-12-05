"""Guard regressions use synthetic bytes and isolated temporary Git repositories."""

import io
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_repository as guard


class GuardPolicyTests(unittest.TestCase):
    def test_text_files_are_blocked_everywhere_including_retired_packaging_notices(self):
        # The installer notices were removed with the frozen offline version.
        for path in (
            "packaging/install-and-use.txt",
            "packaging/model-notices/model-notices.txt",
            "packaging/customer.txt",
            "data/packaging/install-and-use.txt",
            "INSTALL-AND-USE.txt",
        ):
            self.assertIsNotNone(guard.path_rule(path))

    def test_internal_documents_are_blocked_at_the_root_but_readme_is_allowed(self):
        for path in (
            "HANDOFF.md",
            "ROADMAP.md",
            "DEVELOPMENT.md",
            "AGENTS.md",
            "CLAUDE.md",
            "claude.local.md",
            "TEXTBOOK_AI.local.md",
            "TEXTBOOK_GO.local.md",
            "textbooks/notes.md",
        ):
            self.assertEqual(guard.path_rule(path), "local-only-document")
        self.assertIsNone(guard.path_rule("README.md"))
        self.assertIsNone(guard.path_rule("src/kb_agent/llm/assets/deepseek_v41_1017/README.md"))

    def test_forbidden_paths_never_read_blob_metadata_or_content(self):
        for path in (
            "data/sample.json",
            "OUTPUT/result.md",
            "storage/index.json",
            "src/.cache/cached.py",
            ".env",
            ".env.local",
            "nested/.env.example",
            ".ENV.EXAMPLE",
            "keys/id_ed25519",
            "config/secrets.toml",
            ".npmrc",
            "example.PDF",
            "notes.docx",
            "sheet.csv",
            "chroma.sqlite3-wal",
            "bundle.zip",
            "model.gguf",
            "private.pem",
            "data./sample.json",
            "output /result.json",
            "../outside.py",
            "C:/outside.py",
            "tab\tname.py",
        ):
            with self.subTest(path=path), patch.object(guard, "git") as read:
                self.assertTrue(guard.inspect(Path.cwd(), [guard.Entry(path, "100644", "a" * 40)]))
                read.assert_not_called()

    def test_code_storage_module_and_normal_unicode_path_are_allowed(self):
        for path in ("src/kb_agent/storage/models.py", "tests/自编 空格.py", ".env.example"):
            with self.subTest(path=path):
                self.assertIsNone(guard.path_rule(path))

    def test_symlink_submodule_and_unmerged_index_never_read_blobs(self):
        for mode, stage in (("120000", 0), ("160000", 0), ("100644", 2)):
            with self.subTest(mode=mode, stage=stage), patch.object(guard, "git") as read:
                self.assertTrue(
                    guard.inspect(Path.cwd(), [guard.Entry("safe.py", mode, "a" * 40, stage)])
                )
                read.assert_not_called()

    def test_oversized_blob_only_reads_size(self):
        with patch.object(guard, "git", return_value=str(guard.MAX_BYTES + 1).encode()) as read:
            result = guard.inspect(Path.cwd(), [guard.Entry("safe.py", "100644", "a" * 40)])
        self.assertEqual(result, [(1, "oversized-blob")])
        self.assertEqual(read.call_args.args[1], "cat-file")
        self.assertEqual(read.call_args.args[2], "-s")
        self.assertEqual(read.call_count, 1)

    def test_bad_size_or_mismatched_blob_fails_closed(self):
        for replies in ([b"bad"], [b"-1"], [b"5", b"shorter"]):
            with self.subTest(replies=replies), patch.object(guard, "git", side_effect=replies):
                with self.assertRaises(guard.GuardError):
                    guard.inspect(Path.cwd(), [guard.Entry("safe.py", "100644", "a" * 40)])

    def test_only_exact_pinned_public_vocabulary_gets_the_size_exception(self):
        path = guard.PUBLIC_VOCABULARY
        raw = (Path(__file__).resolve().parents[1] / path).read_bytes()
        self.assertEqual(len(raw), guard.PUBLIC_VOCABULARY_BYTES)
        with patch.object(guard, "git", side_effect=[str(len(raw)).encode(), raw]):
            self.assertEqual(guard.inspect(Path.cwd(), [guard.Entry(path, "100644", "a" * 40)]), [])
        self.assertEqual(guard.content_rule(b"x" + raw[1:], path), "unreviewed-tokenizer-asset")
        for other_path in ("tokenizer.json", path.upper()):
            with patch.object(guard, "git", return_value=str(len(raw)).encode()) as read:
                self.assertEqual(
                    guard.inspect(Path.cwd(), [guard.Entry(other_path, "100644", "a" * 40)]),
                    [(1, "oversized-blob")],
                )
                self.assertEqual(read.call_count, 1)

    def test_document_binary_and_invalid_utf8_content_are_rejected(self):
        for raw in (b"%PDF-1.7", b"PK\x03\x04content", b"data\0data", b"\xff"):
            with self.subTest(raw=raw):
                self.assertIsNotNone(guard.content_rule(raw, "renamed.md"))

    def test_service_tokens_and_private_key_headers_are_rejected(self):
        values = (
            "sk-" + "a" * 32,
            "hf_" + "b" * 32,
            "ghp_" + "c" * 36,
            "github_pat_" + "d" * 40,
            "AKIA" + "E" * 16,
            "xoxb-" + "f" * 30,
            "Bearer " + "g" * 30,
            "-----BEGIN " + "ENCRYPTED PRIVATE KEY-----",
            "-----BEGIN " + "PGP PRIVATE KEY BLOCK-----",
        )
        for value in values:
            with self.subTest(prefix=value[:4]):
                self.assertEqual(
                    guard.content_rule(value.encode(), "example.py"), "suspected-credential"
                )

    def test_literal_credentials_rejected_in_source_and_dotenv_template(self):
        for field in ("api_key", "HF_TOKEN", "password", "client_secret"):
            value = "synthetic" + "-unapproved-value"
            with self.subTest(field=field):
                self.assertEqual(
                    guard.content_rule(f'{field} = "{value}"'.encode(), "example.py"),
                    "suspected-credential",
                )
                self.assertEqual(
                    guard.content_rule(f"{field}={value}\n".encode(), ".env.example"),
                    "suspected-credential",
                )

    def test_placeholders_dynamic_expressions_and_hashes_are_allowed(self):
        source = b"""api_key=os.environ["SILICONFLOW_API_KEY"],
api_key=get_key()
api_key=existing_key
api_key="test-key"
"""
        self.assertIsNone(guard.content_rule(source, "example.py"))
        self.assertIsNone(
            guard.content_rule(b"SILICONFLOW_API_KEY=your_siliconflow_api_key\n", ".env.example")
        )
        self.assertIsNone(guard.content_rule(("sha256:" + "a" * 64).encode(), "uv.lock"))
        template = "SILICONFLOW_API_KEY=sk-" + "your-siliconflow-key\n"
        self.assertIsNone(guard.content_rule(template.encode(), ".env.example"))
        disguised = "sk-" + "your-siliconflow-key-extra"
        self.assertEqual(
            guard.content_rule(disguised.encode(), "example.py"), "suspected-credential"
        )

    def test_tokenizer_spec_is_not_a_token_but_credentials_are_still_rejected(self):
        spec = "nfkc-casefold:cjk-basic-bigram:single-han:latin-numeric-ids-v1"
        for field in ("tokenizer", "TOKENIZER"):
            self.assertIsNone(guard.content_rule(f'"{field}": "{spec}"'.encode(), "index.py"))
            self.assertIsNone(guard.content_rule(f"{field}={spec}\n".encode(), ".env.example"))
            token = "hf_" + "a" * 32
            self.assertEqual(
                guard.content_rule(f'{field}="{token}"'.encode(), "index.py"),
                "suspected-credential",
            )
        for field in ("token", "access_token", "tokenizer_token", "tokenizer_password"):
            for path, assignment in (
                ("index.py", f'{field}="{spec}"'),
                (".env.example", f"{field}={spec}\n"),
            ):
                self.assertEqual(
                    guard.content_rule(assignment.encode(), path), "suspected-credential"
                )

    def test_only_reviewed_nonsecret_field_value_pairs_are_allowed(self):
        pairs = (
            ("input_tokens_source", "server_tokenizer"),
            ("input_tokens_source", "utf8_upper_bound"),
            ("input_tokens_source", "profile_tokenizer_with_margin"),
            ("llm_max_tokens_field", "max_tokens"),
            ("llm_max_tokens_field", "max_completion_tokens"),
            ("llm_api_key_env", "KNOWTRACE_LLM_API_KEY"),
            ("network_api_key_env", "KNOWTRACE_LLM_API_KEY"),
        )
        for field, value in pairs:
            for path, source in (
                ("settings.py", f'{field} = "{value}"'),
                ("settings.json", f'"{field}": "{value}"'),
                (".env.example", f"{field.upper()}={value}\n"),
                (".env.example", f'{field.upper()}="{value}"\n'),
            ):
                with self.subTest(field=field, path=path, source=source):
                    self.assertIsNone(guard.content_rule(source.encode(), path))

    def test_nonsecret_exceptions_do_not_allow_other_fields_or_values(self):
        pairs = (
            ("input_tokens_source", "unreviewed-source"),
            ("input_tokens_source", "SERVER_TOKENIZER"),
            ("llm_max_tokens_field", "unreviewed-field"),
            ("llm_api_key_env", "UNREVIEWED_API_KEY"),
            ("llm_api_key_env", "knowtrace_llm_api_key"),
            ("network_api_key_env", "UNREVIEWED_API_KEY"),
            ("network_api_key_env", "knowtrace_llm_api_key"),
            ("input_tokens_source_extra", "server_tokenizer"),
            ("access_token", "server_tokenizer"),
            ("other_api_key_env", "KNOWTRACE_LLM_API_KEY"),
            ("api_key", "max_tokens"),
            ("llm_max_tokens_field", "server_tokenizer"),
        )
        for field, value in pairs:
            for path, source in (
                ("settings.py", f'{field} = "{value}"'),
                (".env.example", f"{field.upper()}={value}\n"),
            ):
                with self.subTest(field=field, path=path):
                    self.assertEqual(
                        guard.content_rule(source.encode(), path), "suspected-credential"
                    )

    def test_token_patterns_precede_even_the_reviewed_config_exception(self):
        value = "sk-" + "a" * 32
        for field in guard.SAFE_CONFIG_ASSIGNMENTS:
            with patch.dict(guard.SAFE_CONFIG_ASSIGNMENTS, {field: {value}}):
                for path, source in (
                    ("settings.py", f'{field} = "{value}"'),
                    (".env.example", f"{field.upper()}={value}\n"),
                ):
                    with self.subTest(field=field, path=path):
                        self.assertEqual(
                            guard.content_rule(source.encode(), path), "suspected-credential"
                        )

    def test_nul_delimited_index_parsing_handles_spaces_unicode_and_tabs(self):
        paths = ["normal name.py", "自编.py", "tab\tname.py"]
        raw = b"".join(b"100644 " + b"a" * 40 + b" 0\t" + p.encode() + b"\0" for p in paths)
        with patch.object(guard, "git", return_value=raw):
            self.assertEqual([e.path for e in guard.entries(Path.cwd(), True)], paths)

    def test_malformed_index_metadata_fails_closed(self):
        with patch.object(guard, "git", return_value=b"100644 invalid 0\tx.py\0"):
            with self.assertRaises(guard.GuardError):
                guard.entries(Path.cwd(), True)

    def test_git_failure_does_not_print_captured_error(self):
        result = subprocess.CompletedProcess(["git"], 1, b"", b"synthetic-private-detail")
        output = io.StringIO()
        with patch.object(guard.subprocess, "run", return_value=result), redirect_stdout(output):
            self.assertEqual(guard.main([]), 2)
        self.assertNotIn("synthetic-private-detail", output.getvalue())


class GuardIndexTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="kb-guard-synthetic-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        # Fixture Git configuration is isolated from real user configuration and hooks.
        self.env = os.environ.copy()
        self.env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull)
        for key in tuple(self.env):
            if key.startswith("GIT_") and key not in {"GIT_CONFIG_GLOBAL", "GIT_CONFIG_SYSTEM"}:
                del self.env[key]
        self.run_git("init", "--quiet")
        self.run_git("config", "user.name", "Synthetic guard fixture")
        self.run_git("config", "user.email", "synthetic@example.invalid")
        self.run_git("config", "core.hooksPath", str(self.root / "no-hooks"))
        self.run_git("config", "commit.gpgsign", "false")

    def run_git(self, *args):
        return subprocess.run(
            ["git", *args], cwd=self.root, env=self.env, check=True, capture_output=True
        ).stdout

    def write(self, path, content):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    def check(self, *args, subdir=None):
        return subprocess.run(
            [sys.executable, "-B", str(Path(guard.__file__).resolve()), *args],
            cwd=self.root / subdir if subdir else self.root,
            env=self.env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )

    def test_clean_unborn_repository_and_untracked_private_file(self):
        self.write("safe.py", "value = 1\n")
        self.write(".env", "synthetic content only")
        self.run_git("add", "safe.py")
        result = self.check()
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("1 entries checked", result.stdout)

    def test_staged_secret_is_rejected_even_if_worktree_was_cleaned(self):
        self.write("safe.py", "value = '" + "sk-" + "x" * 32 + "'\n")
        self.run_git("add", "safe.py")
        self.write("safe.py", "value = 1\n")
        result = self.check()
        self.assertEqual(result.returncode, 1)
        self.assertIn("suspected-credential", result.stdout)
        self.assertNotIn("safe.py", result.stdout)
        self.assertNotIn("x" * 32, result.stdout)
        self.assertEqual(result.stderr, "")

    def test_unstaged_secret_is_not_read_instead_of_safe_index_version(self):
        self.write("safe.py", "value = 1\n")
        self.run_git("add", "safe.py")
        self.write("safe.py", "value = '" + "sk-" + "x" * 32 + "'\n")
        self.assertEqual(self.check().returncode, 0)

    def test_all_scope_and_subdirectory_resolve_repository_root(self):
        self.write("safe.py", "value = 1\n")
        self.write("data/fake.md", "self-authored test fixture\n")
        (self.root / "src").mkdir()
        self.run_git("add", "safe.py", "data/fake.md")
        # This commit is confined to the disposable synthetic test repository.
        self.run_git("commit", "--quiet", "-m", "synthetic fixture")
        self.assertEqual(self.check("--staged", subdir="src").returncode, 0)
        result = self.check("--all", subdir="src")
        self.assertEqual(result.returncode, 1)
        self.assertIn("2 entries checked", result.stdout)
        self.assertIn("private-directory", result.stdout)
        self.assertNotIn("fake.md", result.stdout)

    def test_staged_deletion_of_forbidden_file_is_allowed(self):
        self.write("fake.pdf", "self-authored test fixture\n")
        self.run_git("add", "fake.pdf")
        self.run_git("commit", "--quiet", "-m", "synthetic fixture")
        self.run_git("rm", "--quiet", "fake.pdf")
        result = self.check()
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("0 entries checked", result.stdout)

    def test_staged_rename_to_forbidden_extension_is_rejected(self):
        self.write("fake.md", "self-authored test fixture\n")
        self.run_git("add", "fake.md")
        self.run_git("commit", "--quiet", "-m", "synthetic fixture")
        self.run_git("mv", "fake.md", "fake.pdf")
        self.assertEqual(self.check().returncode, 1)


if __name__ == "__main__":
    unittest.main()
