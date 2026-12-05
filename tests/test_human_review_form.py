"""Review material bindings and embedded script boundaries stay local and blind."""

import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kb_agent.evaluation.common import digest
from kb_agent.evaluation.human_review_form import render


def example():
    material = dict(question="</script><script>outside()</script>", answer="self-authored")
    sha = digest(material)
    unit = dict(key="case/t1/fixed", id="point:p1", kind="point", material=material, sha256=sha)
    template = dict(
        protocol="quality-human-v1",
        execution_sha256="e" * 64,
        rubric="r" * 64,
        selected=[unit["key"]],
        reviewer="",
        confirmed_by_human=False,
        judgments=[
            dict(
                key=unit["key"],
                id=unit["id"],
                unit_sha256=sha,
                verdict="uncertain",
                reason="待人工填写",
            )
        ],
    )
    return template, [unit]


def test_html_has_matching_nonce_and_escapes_closing_script():
    template, units = example()
    text = render(template, units, "self-authored rubric")
    assert "</script><script>outside()" not in text
    nonce = re.search(r"script-src 'nonce-([^']+)'", text).group(1)
    assert text.count(f'nonce="{nonce}"') == 2
    assert "form-action 'none'" in text and "default-src 'none'" in text
    encoded = re.search(r'<script id="review-data"[^>]*>(.*?)</script>', text, re.S).group(1)
    assert json.loads(encoded)["units"] == units
    assert template["confirmed_by_human"] is False


def test_changed_material_or_already_signed_template_cannot_be_rendered():
    template, units = example()
    units[0]["material"]["answer"] = "changed after hashing"
    with pytest.raises(ValueError):
        render(template, units, "rubric")
    template["confirmed_by_human"] = True
    with pytest.raises(ValueError):
        render(template, [], "rubric")


def test_display_additions_cannot_replace_unit_or_execution_binding():
    for damage in ("unit_sha256", "execution_sha256", "sha256"):
        template, units = example()
        view = dict(
            unit_sha256=units[0]["sha256"],
            execution_sha256=template["execution_sha256"],
            question="display only",
        )
        view["sha256"] = digest(view)
        view[damage] = "changed"
        units[0]["display"] = view
        with pytest.raises(ValueError):
            render(template, units, "rubric")
