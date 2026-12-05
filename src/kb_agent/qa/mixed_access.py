"""Historical mixed evidence verification, never restoration of a live QA seal."""

import json
import re
from copy import deepcopy
from dataclasses import asdict, dataclass

from kb_agent.grounding import instruction_marks
from kb_agent.grounding.grounded_answer import claim_evidence_limit, resolve_answer
from kb_agent.grounding.mixed_evidence import _mixed_payload, _same, kept_catalog, web_source
from kb_agent.grounding.prompt_guard import equivalent_payload
from kb_agent.grounding.support_check import replay_support
from kb_agent.network.control import WebError
from kb_agent.network.snapshots import ID, SnapshotRef
from kb_agent.retrieval.library import LibraryQueryError

# Display-only answer fields projected from the process receipt, never evidence.
FINDINGS = ("network_summary", "blocked_sources", "network_queries")
WEB_FIELDS = (
    "source_id",
    "source",
    "location",
    "record_text_sha256",
    "source_type",
    "url",
    "original_url",
    "fetched_at",
    "published_at",
    "extractor_version",
    "page_truncated",
)


def requires_mixed_access(run):
    # Inspect every structured output copy, including answer-embedded citations
    # and equivalents. A stale/forged local label must not bypass the web gate.
    # The per-call model records (#22) are request diagnostics, not output: an agent's
    # action schema there names "tool" (and, with web tools, "url") properties of its own.
    pending = [{key: value for key, value in run.items() if key != "model_calls"}]
    while pending:
        value = pending.pop()
        if type(value) is list:
            pending.extend(value)
        elif type(value) is dict:
            if (
                "mixed_evidence" in value
                or "network_process" in value
                or value.get("source_type", "local") != "local"
                or value.get("scope") == "web_snapshot"
                or value.get("tool") in {"web_search", "fetch_page", "review_web"}
                or value.get("url") is not None
                or value.get("fetched_at") is not None
                or {
                    "original_url",
                    "published_at",
                    "extractor_version",
                    "page_truncated",
                    "snapshot_sha256",
                }
                & set(value)
            ):
                return True
            pending.extend(value.values())
    return False


def fitted_out(run):
    """The sealed items a context fit left out of the sent request (#15); [] if it fitted."""
    fit = run.get("evidence_fit")
    if fit is None:
        return []
    if type(fit) is not dict or fit.get("version") != 1 or type(fit.get("omitted")) is not list:
        raise ValueError
    return fit["omitted"]


def _project_answer(identifier, value, resolved, *, process=None):
    """Public field allowlist; no paths, raw pages or snapshot storage references."""
    answer = deepcopy(resolved)
    evidence = {e["evidence_id"]: e for e in value["evidence"]}
    citations = {}
    for claim in answer["claims"]:
        projected = []
        for key in claim["evidence_ids"]:
            item = evidence[key]
            source = item["source"]
            if item["scope"] == "web_snapshot":
                source = {k: source[k] for k in WEB_FIELDS}
            citation = dict(
                request_id=identifier,
                snapshot_id=value["snapshot_id"],
                evidence_id=key,
                supporting_quote=item["text"],
                source=deepcopy(source),
                scope=item["scope"],
                parent_text_sha256=item["parent_text_sha256"],
                start=item["start"],
                end=item["end"],
                equivalent_sources=deepcopy(item["equivalent_sources"]),
                quote_origin="program_resolved_from_sent_evidence",
                semantic_review="pending",
            )
            citations[key] = citation
            projected.append(citation)
        claim["citations"] = projected
    answer["source_notes"] = (
        [dict(code="LOCAL_FALLBACK", failures=value["network_failures"])]
        if value["version"] == "mixed-local-fallback-v1"
        else [dict(code="NETWORK_INCOMPLETE", failures=value["network_failures"])]
        if value["network_failures"]
        else []
    )
    if process is not None:
        from kb_agent.qa.web_findings import project_findings

        answer.update(project_findings(process))
    return answer, citations


def _validate_snapshot(run, reader):
    from kb_agent.agents.network_tools import UNAVAILABLE
    from kb_agent.qa.pipeline import freeze_retrieval

    value = run["mixed_evidence"]
    if (
        type(value) is not dict
        or set(value)
        != {
            "version",
            "snapshot_id",
            "corpus_id",
            "source_mode",
            "catalog",
            "evidence",
            "network_failures",
        }
        or value["version"] not in {"mixed-evidence-v1", "mixed-local-fallback-v1"}
        or run["corpus"] != "library"
        or not ID.fullmatch(value["snapshot_id"])
        or run["snapshot_id"] != value["snapshot_id"]
        or run["corpus_id"] != value["corpus_id"]
        or type(value["catalog"]) is not list
        or not 0 <= len(value["catalog"]) <= 32
        or type(value["evidence"]) is not list
        or len(value["evidence"]) != len(value["catalog"])
        or not _same(run["sent_catalog"], kept_catalog(value["catalog"], fitted_out(run)))
        or value["source_mode"] not in {"local_first", "balanced"}
        or type(value["network_failures"]) is not list
        or len(value["network_failures"]) > 16
        or any(
            set(f) != {"tool", "error_code"}
            or f["tool"] not in {"web_search", "fetch_page", "review_web"}
            or f["error_code"] not in UNAVAILABLE
            for f in value["network_failures"]
        )
    ):
        raise ValueError
    if value["version"] == "mixed-local-fallback-v1":
        # Preserve fixed retrieval's own chunk/source-record/equivalent contract.
        # Never pass web identity through the ordinary local parser.
        local = {k: value[k] for k in ("snapshot_id", "corpus_id", "catalog", "evidence")}
        _, canonical = freeze_retrieval(local)
        if not _same(value["evidence"], [asdict(e) for e in canonical.values()]):
            raise ValueError
        return value, dict(
            corpus="library", request_id=run["request_id"], sent_catalog=value["catalog"]
        )
    locals_, local_evidence, parents, ids, pages = [], [], {}, set(), {}
    for row, item in zip(value["catalog"], value["evidence"], strict=True):
        if (
            set(row)
            != {
                "id",
                "parent_evidence_id",
                "parent_text_sha256",
                "start",
                "end",
                "text",
                "metadata",
                "equivalent_sources",
            }
            or not re.fullmatch(r"E[1-5]\.S[1-9][0-9]*", row["id"])
            or row["id"] in ids
            or row["parent_evidence_id"] != row["id"].split(".")[0]
            or type(row["start"]) is not int
            or type(row["end"]) is not int
            or type(row["text"]) is not str
            or not row["text"].strip()
            or not 0 <= row["start"] < row["end"]
            or row["end"] - row["start"] != len(row["text"])
            or len(row["text"]) > 1000
            or row["equivalent_sources"] != []
        ):
            raise ValueError
        ids.add(row["id"])
        meta = row["metadata"]
        kind = meta.get("source_type", "local")
        parent = row["parent_evidence_id"]
        signature = (kind, json.dumps(meta, sort_keys=True), row["parent_text_sha256"])
        if parent in parents and parents[parent] != signature:
            raise ValueError
        parents[parent] = signature
        if kind == "local":
            locals_.append(row)
            local_evidence.append(item)
            continue
        if kind != "web" or meta["run_id"] != run["request_id"]:
            raise ValueError
        ref = SnapshotRef(meta["run_id"], meta["snapshot_id"], meta["snapshot_sha256"])
        if ref not in pages:
            pages[ref] = reader.read_snapshot(ref)
        page = pages[ref]
        source = web_source(page, ref)
        expected_meta = dict(
            source,
            source_id=f"web:{ref.run_id}:{ref.snapshot_id}",
            source=page.final_url,
            location=page.final_url,
        )
        expected_item = dict(
            evidence_id=row["id"],
            parent_evidence_id=parent,
            text=row["text"],
            source=expected_meta,
            scope="web_snapshot",
            parent_text_sha256=source["record_text_sha256"],
            start=row["start"],
            end=row["end"],
            equivalent_sources=[],
        )
        if (
            row["end"] > len(page.text)
            or page.text[row["start"] : row["end"]] != row["text"]
            or row["parent_text_sha256"] != source["record_text_sha256"]
            or not _same(meta, expected_meta)
            or not _same(item, expected_item)
        ):
            raise ValueError
    if list(parents) != [f"E{i}" for i in range(1, len(parents) + 1)] or sum(
        v[0] == "web" for v in parents.values()
    ) > (2 if value["source_mode"] == "local_first" else 3):
        raise ValueError
    _, canonical = freeze_retrieval(
        dict(
            snapshot_id=value["snapshot_id"],
            corpus_id=value["corpus_id"],
            catalog=locals_,
            evidence=local_evidence,
            agent_retrieval={},
        )
    )
    if not _same(local_evidence, [asdict(e) for e in canonical.values()]):
        raise ValueError
    return value, dict(corpus="library", request_id=run["request_id"], sent_catalog=locals_)


@dataclass
class MixedHistory:
    answer: dict
    citations: dict
    local_run: dict
    reader: object
    library_access: object

    def check(self):
        self.reader.check()
        self.library_access.historical(self.local_run)
        self.reader.check()


def validate_history(run, network, library_access, *, memory=None):
    """Re-read current policy and immutable bytes; never send a network request."""
    try:
        if network is None or run.get("state") != "completed":
            raise ValueError
        reader = network.historical_reader(run["request_id"])
        value, local_run = _validate_snapshot(run, reader)
        library_access.historical(local_run)
        if value["catalog"]:
            payload = run["sent_payload"]
            if json.loads(payload["messages"][1]["content"])["question"] != run["question"]:
                raise ValueError
            expected = _mixed_payload(
                value,
                run["question"],
                payload["model"],
                payload["max_tokens"],
                memory=memory,
                evidence_limit=claim_evidence_limit(payload),
                omitted=fitted_out(run),
                instruction_marks=json.loads(payload["messages"][1]["content"]).get(
                    instruction_marks.VERSION_KEY
                )
                or False,
            )
            if not equivalent_payload(payload, expected):
                raise ValueError
            resolved = resolve_answer(
                run["raw_response"],
                run["sent_catalog"],
                payload,
                _payload_builder=lambda *args: expected,
            )
        else:
            if "sent_payload" in run or "raw_response" in run:
                raise ValueError
            resolved = dict(
                status="insufficient",
                claims=[],
                missing_info=["没有可用证据。"],
                reference_check="not_applicable",
                semantic_review="pending",
            )
        resolved = replay_support(resolved, run["sent_catalog"], run)
        if fitted_out(run):
            resolved["omitted_evidence"] = len(fitted_out(run))
        saved, process = run["answer"], None
        findings = set(FINDINGS) & set(saved)
        if findings or "network_process" in run:
            if findings and not {"network_summary", "blocked_sources"} <= findings:
                raise ValueError
            try:
                # Leads come from the receipt's steps alone: verify its integrity,
                # not current access to every observed URL or page (process view).
                process = network.read_process(run, reader, access=False)["steps"]
            except WebError:
                # Display-only leads must not make the answer unreadable. Without an
                # intact process receipt they are hidden; the answer and its
                # citations still depend only on the selected evidence.
                saved = {k: v for k, v in saved.items() if k not in FINDINGS}
        answer, citations = _project_answer(run["request_id"], value, resolved, process=process)
        if process is not None:
            # Older receipts have no query text or display-only findings. Missing
            # fields equal empty projections, never a new nonempty receipt value.
            saved = {**saved, **{key: saved.get(key, []) for key in FINDINGS}}
        if not _same(answer, saved) or not _same(citations, run["citations"]):
            raise ValueError
        if findings and process is None:
            answer.update(network_summary=[], blocked_sources=[], network_queries=[])
            if any(run["answer"].get(key) for key in FINDINGS):
                answer["network_findings_hidden"] = True
        result = MixedHistory(answer, citations, local_run, reader, library_access)
        result.check()
        return result
    except LibraryQueryError:
        raise
    except Exception:
        raise WebError("WEB_ACCESS_BLOCKED") from None
