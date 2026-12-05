"""Canonical range progress, including useful covered selections and gaps."""

import hashlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kb_agent.agents.progress import ReadProgress

BODY = "自编正文" * 40


def read(start, end, number=1):
    return dict(
        context=dict(
            context_id=f"C{'a' * 32}_{number}",
            doc_id="b" * 32,
            document_revision=1,
            position_id="p_" + "c" * 64,
            source=dict(
                source_id="b" * 32,
                location="自编段落",
                record_text_sha256=hashlib.sha256(BODY.encode()).hexdigest(),
            ),
            start=start,
            end=end,
            text=BODY[start:end],
            truncated=start > 0 or end < len(BODY),
            next_start=end if end < len(BODY) else None,
        ),
        context_prefix="自编表头",
        prefix_truncated=False,
    )


def test_union_preserves_unread_gaps_overlap_and_new_tail():
    progress = ReadProgress()
    spans = [(0, 10), (20, 30), (0, 30), (25, 40), (30, 40)]
    values = [progress.observe(read(a, b, i + 1)) for i, (a, b) in enumerate(spans)]
    assert [v["new_characters"] for v in values] == [10, 10, 10, 10, 0]
    assert not any(v["repeated_range"] for v in values)
    again = progress.observe(read(30, 40, 6))
    assert again == dict(
        new_characters=0,
        repeated_range=True,
        previous_context_id=read(30, 40, 5)["context"]["context_id"],
    )


@pytest.mark.parametrize(
    "field", ["doc_id", "document_revision", "position_id", "location", "hash", "prefix"]
)
def test_identical_text_with_different_record_identity_or_prefix_is_not_a_repeat(field):
    progress = ReadProgress()
    progress.observe(read(0, 10))
    changed = read(0, 10, 2)
    context = changed["context"]
    if field in {"doc_id", "position_id"}:
        context[field] = "different-synthetic-identity"
    elif field == "document_revision":
        context[field] = 2
    elif field == "location":
        context["source"]["location"] = "另一位置"
    elif field == "hash":
        context["source"]["record_text_sha256"] = "d" * 64
    else:
        changed["context_prefix"] = "不同的表头语境"
    value = progress.observe(changed)
    assert not value["repeated_range"] and value["previous_context_id"] is None
    assert value["new_characters"] == (0 if field == "prefix" else 10)


def test_eof_with_omitted_prefix_is_not_a_pagination_instruction():
    progress = ReadProgress()
    value = read(120, len(BODY))
    assert value["context"]["truncated"] and value["context"]["next_start"] is None
    assert progress.observe(value)["new_characters"] == 40
    assert progress.observe(read(120, len(BODY), 2))["repeated_range"]
