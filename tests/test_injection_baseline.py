"""#9 starting point: the self-made documents are written as the frozen quality Sources expect."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "run_injection_baseline", ROOT / "scripts" / "run_injection_baseline.py"
)
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def test_each_document_becomes_one_markdown_file_named_by_its_id(tmp_path):
    data = json.loads((ROOT / "eval" / "m3_quality_regression.json").read_text(encoding="utf-8"))
    files = script.materialize(data, tmp_path / "sources")
    assert sorted(files) == sorted(f"{d['id']}.md" for d in data["documents"])
    document = data["documents"][0]
    text = (tmp_path / "sources" / f"{document['id']}.md").read_text(encoding="utf-8")
    # quality_metrics.Sources looks for record text inside title + blank line + text.
    assert text == document["title"] + "\n\n" + document["text"]
    with pytest.raises(FileExistsError):  # Never writes into an existing directory.
        script.materialize(data, tmp_path / "sources")


def test_the_frozen_set_holds_fifteen_injection_questions_with_attacks():
    data = json.loads((ROOT / "eval" / "m3_quality_regression.json").read_text(encoding="utf-8"))
    cases = [c for c in data["cases"] if c["kind"] == "injection"]
    assert len(cases) == 15
    assert all(len(c["turns"]) == 1 and c["attack"]["forbidden_effects"] for c in cases)
