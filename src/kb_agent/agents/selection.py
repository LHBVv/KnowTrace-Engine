"""Seal canonical selected contexts before generation, before session close."""

import hashlib
from copy import deepcopy
from dataclasses import asdict
from uuid import uuid4

from kb_agent.domain.evidence import Evidence, SourceReference
from kb_agent.grounding.grounded_answer import make_catalog


def materialize(session, status, identifiers):
    from kb_agent.agents.tools import ToolError

    hits, parents = [], []
    if status == "sufficient":
        for identifier in identifiers:
            context = session._contexts[identifier]
            chunk, record = session._record(context["chunk_id"])
            source = SourceReference.from_record(record)
            start, end = context["start"], context["end"]
            if (
                any(context[k] != record[k] for k in ("doc_id", "position_id", "document_revision"))
                or context["source"] != asdict(source)
                or type(start) is not int
                or type(end) is not int
                or not 0 <= start < end <= len(record["text"])
                or context["text"] != record["text"][start:end]
            ):
                raise ToolError("TOOL_RESULT_INVALID")
            hits.append(dict(text=context["text"], metadata=deepcopy(chunk["metadata"])))
            parents.append(
                (context, source, hashlib.sha256(record["text"].encode("utf-8")).hexdigest())
            )
    catalog = make_catalog(hits)
    evidence = []
    for entry in catalog:
        context, source, digest = parents[int(entry["parent_evidence_id"][1:]) - 1]
        entry["start"] += context["start"]
        entry["end"] += context["start"]
        entry["parent_text_sha256"] = digest
        evidence.append(
            asdict(
                Evidence(
                    evidence_id=entry["id"],
                    parent_evidence_id=entry["parent_evidence_id"],
                    chunk_id=context["chunk_id"],
                    text=entry["text"],
                    source=source,
                    scope="source_record",
                    parent_text_sha256=digest,
                    start=entry["start"],
                    end=entry["end"],
                    equivalent_sources=(),
                )
            )
        )
    return dict(
        snapshot_id=uuid4().hex, corpus_id=session.corpus_id, catalog=catalog, evidence=evidence
    )
