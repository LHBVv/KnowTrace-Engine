"""Read-only context from the saved, actually sent catalog; never open a source file."""

import json
from itertools import pairwise

from kb_agent.grounding.grounded_answer import catalog_digest


def saved_citation_context(run, citation):
    catalog = run.get("sent_catalog")
    if not isinstance(catalog, list) or not catalog or len(catalog) > 32:
        return None
    try:
        sent = json.loads(run["sent_payload"]["messages"][1]["content"])
        if sent.get("catalog_sha256") != catalog_digest(catalog):
            return None
        matches = [row for row in catalog if row.get("id") == citation["evidence_id"]]
        if len(matches) != 1:
            return None
        target = matches[0]
        if (
            any(
                target.get(key) != citation.get(key)
                for key in ("start", "end", "parent_text_sha256")
            )
            or target["text"] != citation["supporting_quote"]
        ):
            return None
        meta = target["metadata"]
        if any(meta.get(key) != citation["source"].get(key) for key in ("source_id", "location")):
            return None
        family = sorted(
            (
                row
                for row in catalog
                if row.get("parent_evidence_id") == target["parent_evidence_id"]
                and row.get("parent_text_sha256") == target["parent_text_sha256"]
                and row.get("metadata") == meta
            ),
            key=lambda row: row["start"],
        )
        if any(
            type(row["start"]) is not int
            or type(row["end"]) is not int
            or row["end"] - row["start"] != len(row["text"])
            or not 0 <= row["start"] < row["end"]
            for row in family
        ):
            return None
        if any(left["end"] > right["start"] for left, right in pairwise(family)):
            return None
        index = family.index(target)
        before, after = "", ""
        edge = target["start"]
        for row in reversed(family[:index]):
            if row["end"] != edge:
                break
            before = (row["text"] + before)[-200:]
            edge = row["start"]
            if len(before) == 200:
                break
        edge = target["end"]
        for row in family[index + 1 :]:
            if row["start"] != edge:
                break
            after = (after + row["text"])[:200]
            edge = row["end"]
            if len(after) == 200:
                break
        return dict(
            text=before + target["text"] + after,
            quote_start=len(before),
            quote_end=len(before) + len(target["text"]),
            start=target["start"] - len(before),
            end=target["end"] + len(after),
            origin="saved_sent_catalog",
        )
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
