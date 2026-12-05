"""Source path defenses precede byte reads, parsers and source hashing."""

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.config import ConfigError, LocalSettings, load_settings
from kb_agent.evaluation.common import read_json
from kb_agent.ingestion.import_source import ImportFailure, read_digest
from kb_agent.ingestion.load_documents import DocumentLoadError, load_file, read_header_config
from kb_agent.ingestion.paths import checked_source
from kb_agent.ingestion.xlsx_documents import read_xlsx


@pytest.mark.parametrize("name", [".env/data.txt", ".env.local/data.pdf", ".env.xlsx"])
def test_secret_paths_rejected_before_open_or_hash(tmp_path, name):
    path = tmp_path / name
    with patch.object(Path, "open", side_effect=AssertionError("Source opened")):
        with pytest.raises(DocumentLoadError) as error:
            load_file(path)
        assert error.value.code == "source_path_invalid"
        with pytest.raises(ImportFailure, match="IMPORT_SOURCE_PATH_INVALID"):
            read_digest(path, LocalSettings())


@pytest.mark.parametrize("suffix", [".pdf", ".docx", ".pptx", ".xlsx", ".txt", ".md"])
def test_linked_ancestor_rejected_before_read_or_resolve(tmp_path, suffix):
    path = tmp_path / "linked" / ("synthetic" + suffix)
    with (
        patch.object(Path, "is_junction", new=lambda p: p.name == "linked"),
        patch.object(Path, "resolve", side_effect=AssertionError("Lexical identity erased")),
        patch.object(Path, "open", side_effect=AssertionError("Source opened")),
    ):
        with pytest.raises(DocumentLoadError):
            load_file(path)
        with pytest.raises(ValueError):
            checked_source(path)


def test_headers_xlsx_and_evaluation_reject_secret_paths_before_open(tmp_path):
    path = tmp_path / ".env" / "synthetic.json"
    with patch.object(Path, "open", side_effect=AssertionError("Source opened")):
        with pytest.raises(DocumentLoadError):
            read_header_config(path)
        with pytest.raises(DocumentLoadError):
            read_xlsx(path.with_suffix(".xlsx"))
        with pytest.raises(ValueError):
            read_json(path, LocalSettings())


def test_configuration_link_is_rejected_before_open(tmp_path):
    with (
        patch.object(Path, "is_junction", return_value=True),
        patch.object(Path, "open", side_effect=AssertionError("Source opened")),
        pytest.raises(ConfigError),
    ):
        load_settings(tmp_path / "synthetic.toml")


def test_explicit_self_authored_file_needs_no_permission_configuration(tmp_path):
    path = tmp_path / "synthetic.txt"
    path.write_text("Self-authored ordinary source", encoding="utf-8")
    result = load_file(path, settings=LocalSettings())
    assert result.records[0]["text"] == "Self-authored ordinary source"
