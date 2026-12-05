"""显式配置、优先级与调用两端的边界；只使用自编临时 TOML。"""

import os
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kb_agent.config import MAX_CONFIG_BYTES, ConfigError, LocalSettings, load_settings

TEST_CHAT_ENV = "KNOWTRACE_TEST_CHAT_KEY"
TEST_SEARCH_ENV = "KNOWTRACE_TEST_SEARCH_KEY"


class LocalConfigTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="synthetic-config-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / "local.toml"

    def test_search_key_variable_is_explicit_and_independent_of_generation(self):
        settings = LocalSettings(
            llm_api_key_env=TEST_CHAT_ENV,
            network_api_key_env=TEST_SEARCH_ENV,
        )
        self.assertEqual(settings.llm_api_key_env, "KNOWTRACE_TEST_CHAT_KEY")
        self.assertEqual(settings.network_api_key_env, "KNOWTRACE_TEST_SEARCH_KEY")
        for name in ("", "bad name", "123key", "key=value", "x" * 129):
            with self.subTest(name=name), self.assertRaises(ValidationError):
                LocalSettings(network_api_key_env=name)

    def test_defaults_do_not_construct_implicit_sources_or_open_files(self):
        with ExitStack() as stack:
            for name in (
                "EnvSettingsSource",
                "DotEnvSettingsSource",
                "SecretsSettingsSource",
                "CliSettingsSource",
            ):
                stack.enter_context(
                    patch(
                        "pydantic_settings.main." + name,
                        side_effect=AssertionError("implicit source"),
                    )
                )
            stack.enter_context(patch("builtins.open", side_effect=AssertionError("file read")))
            stack.enter_context(patch("io.open", side_effect=AssertionError("file read")))
            stack.enter_context(
                patch.dict(
                    os.environ,
                    {"PORT": "999999", "MODEL_ALIAS": "external", "HF_TOKEN": "synthetic-secret"},
                )
            )
            settings = load_settings()
        self.assertIsNone(settings.llm_base_url)
        self.assertEqual(settings.llm_auth, "env")
        self.assertEqual(settings.model_alias, "Qwen3-30B-A3B-Instruct-2507")
        self.assertEqual(
            (settings.context_tokens, settings.max_output_tokens, settings.repair_max_tokens),
            (4096, 1024, 512),
        )

    def test_unknown_fields_cannot_inject_sources_or_remote_endpoints(self):
        for values in (
            {"host": "example.invalid"},
            {"base_url": "https://example.invalid"},
            {"_env_file": "synthetic.env"},
            {"_secrets_dir": "synthetic-secret"},
            {"_cli_parse_args": True},
            {"_build_sources": []},
        ):
            with (
                self.subTest(field=next(iter(values))),
                patch("io.open", side_effect=AssertionError("file read")),
                patch(
                    "pydantic_settings.main.EnvSettingsSource",
                    side_effect=AssertionError("env read"),
                ),
            ):
                with self.assertRaises(ValidationError):
                    LocalSettings(**values)

    def test_pydantic_debug_does_not_log_config_values(self):
        with (
            patch.dict(os.environ, {"PYDANTIC_SETTINGS_DEBUG": "true"}),
            patch("pydantic_settings.main.logger.isEnabledFor", return_value=True),
            patch("pydantic_settings.main.logger.debug") as log,
        ):
            LocalSettings(model_alias="synthetic-private-alias")
        log.assert_not_called()

    def test_config_then_explicit_cli_priority(self):
        self.path.write_text(
            'parse_timeout_seconds = 2\nmodel_alias = "synthetic-local"\n', encoding="utf-8"
        )
        self.assertEqual(load_settings(self.path).parse_timeout_seconds, 2)
        settings = load_settings(self.path, parse_timeout_seconds=1)
        self.assertEqual(settings.parse_timeout_seconds, 1)
        self.assertEqual(settings.model_alias, "synthetic-local")

    def test_relative_directories_use_config_parent_and_do_not_create_anything(self):
        self.path.write_text(
            'retrieval_profile = "qwen-rerank-v1"\ndata_dir = "synthetic-data"\nembedding_model_dir = "synthetic-models"\nreranker_model_dir = "synthetic-runtime"\n',
            encoding="utf-8",
        )
        with patch("os.getcwd", return_value=str(self.root / "different-cwd")):
            settings = load_settings(self.path)
        self.assertEqual(settings.data_dir, self.root / "synthetic-data")
        self.assertEqual(settings.embedding_model_dir, self.root / "synthetic-models")
        self.assertEqual(settings.reranker_model_dir, self.root / "synthetic-runtime")
        self.assertFalse(settings.data_dir.exists())
        self.assertFalse(settings.embedding_model_dir.exists())
        self.assertFalse(settings.reranker_model_dir.exists())

    def test_paths_are_literal_and_do_not_expand_environment_variables(self):
        self.path.write_text('data_dir = "%SYNTHETIC_DIR%"\n', encoding="utf-8")
        with patch.dict(os.environ, {"SYNTHETIC_DIR": "must-not-be-used"}):
            settings = load_settings(self.path)
        self.assertEqual(settings.data_dir, self.root / "%SYNTHETIC_DIR%")

    def test_invalid_local_paths_are_rejected(self):
        for value in (
            "",
            " ",
            "~",
            "https://example.invalid",
            r"\\example.invalid\share",
            r"\\?\C:\model",
            r"C:relative",
            r"\root-relative",
            "folder:stream",
            "folder?",
            "CON.toml",
            "NUL",
            "folder/COM1/models",
            "C:/models/AUX",
            "folder ",
            "bad\nname",
            1,
            False,
        ):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                LocalSettings(data_dir=value)

    @unittest.skipIf(os.name == "nt", "POSIX path rules")
    def test_posix_absolute_paths_pass_and_windows_paths_are_rejected(self):
        settings = LocalSettings(data_dir="/srv/knowtrace/data")
        self.assertEqual(settings.data_dir, Path("/srv/knowtrace/data"))
        for value in ("C:/models", r"C:\models", r"\\server\share", "//server/share/x", r"a\b"):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                LocalSettings(data_dir=value)

    def test_invalid_port_alias_and_budget_relationships(self):
        for values in (
            {"api_port": 0},
            {"api_port": 65536},
            {"api_port": True},
            {"api_port": "8080"},
            {"context_tokens": True},
            {"max_output_tokens": 0},
            {"max_output_tokens": 4096},
            {"repair_max_tokens": 4096},
            {"context_tokens": 512},
            {"model_alias": ""},
            {"model_alias": "bad\nname"},
        ):
            with self.subTest(values=values), self.assertRaises(ValidationError):
                LocalSettings(**values)

    def test_missing_malformed_oversized_and_unknown_config_are_anonymous(self):
        for content in (
            None,
            'api_port = "synthetic-private-value"',
            'invalid = "unterminated',
            "x" * (MAX_CONFIG_BYTES + 1),
            'unknown_field = "synthetic-private-value"',
        ):
            with self.subTest(kind=type(content).__name__):
                if content is not None:
                    self.path.write_text(content, encoding="utf-8")
                with self.assertRaises(ConfigError) as caught:
                    load_settings(self.path)
                self.assertNotIn(str(self.root), str(caught.exception))
                self.assertNotIn("synthetic-private-value", str(caught.exception))

    def test_env_or_nonlocal_config_is_rejected_before_opening(self):
        for path in (
            self.root / ".env",
            self.root / ".env.toml",
            self.root / ".env" / "local.toml",
            self.root / "settings.json",
            self.root / "NUL.toml",
            self.root / "CON.toml",
            self.root / "LPT1" / "local.toml",
            Path(r"\\example.invalid\share\local.toml"),
        ):
            with (
                self.subTest(path=path),
                patch("io.open", side_effect=AssertionError("must not open")),
            ):
                with self.assertRaises(ConfigError):
                    load_settings(path)


if __name__ == "__main__":
    unittest.main()
