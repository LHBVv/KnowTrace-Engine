"""Frozen UI context never opens files or borrows a different source/version."""

import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kb_agent.grounding.grounded_answer import build_payload, make_catalog
from kb_agent.qa.citation_context import saved_citation_context


def fixture():
    catalog = make_catalog(
        [
            dict(
                text="前😀" * 120 + "目标。" * 80 + "后文" * 120,
                metadata=dict(source_id="synthetic", source="自编", location="一"),
            )
        ],
        max_characters=80,
    )
    row = catalog[3]
    citation = dict(
        evidence_id=row["id"],
        supporting_quote=row["text"],
        start=row["start"],
        end=row["end"],
        parent_text_sha256=row["parent_text_sha256"],
        source=dict(source_id="synthetic", location="一"),
    )
    return dict(
        sent_catalog=catalog, sent_payload=build_payload("自编问题", catalog, "local")
    ), citation


def test_contiguous_saved_context_is_bounded_and_exact():
    run, citation = fixture()
    context = saved_citation_context(run, citation)
    assert (
        context["text"][context["quote_start"] : context["quote_end"]]
        == citation["supporting_quote"]
    )
    assert context["quote_start"] == 200
    assert len(context["text"]) - context["quote_end"] == 200
    assert context["start"] == citation["start"] - 200


def test_missing_payload_tampered_catalog_and_wrong_source_have_no_context():
    run, citation = fixture()
    for field in ("sent_payload", "sent_catalog"):
        old = deepcopy(run)
        del old[field]
        assert saved_citation_context(old, citation) is None
    tampered = deepcopy(run)
    tampered["sent_catalog"][0]["text"] = "其他内容"
    assert saved_citation_context(tampered, citation) is None
    wrong = deepcopy(citation)
    wrong["source"]["source_id"] = "other"
    assert saved_citation_context(run, wrong) is None


def test_gap_and_different_parent_are_not_filled():
    run, citation = fixture()
    catalog = run["sent_catalog"]
    catalog[2]["parent_evidence_id"] = "different"
    run["sent_payload"] = build_payload("自编问题", catalog, "local")
    context = saved_citation_context(run, citation)
    assert context["quote_start"] == 0
    assert context["start"] == citation["start"]
