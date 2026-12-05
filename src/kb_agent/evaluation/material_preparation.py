"""Explicit source snapshots and candidate questions; no models, scoring or external calls."""

import hashlib
import json
import re
import sys
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

from kb_agent.config import load_settings
from kb_agent.evaluation.common import digest, main_checkout, read_json, unique_quote_span
from kb_agent.evaluation.quality import identifier, keyed, text
from kb_agent.ingestion import ocr
from kb_agent.ingestion.import_pipeline import parser_version
from kb_agent.ingestion.import_source import SUPPORTED, require_source
from kb_agent.ingestion.parse_source import parse_source
from kb_agent.model_assets import ROOT
from kb_agent.observability.anonymous_log import LogArgumentParser, RunLog
from kb_agent.storage.database import checked_local_path

QUESTION_TYPES = {
    "fact",
    "condition_negation",
    "table_value",
    "sequence",
    "cross_document",
    "cross_period",
    "multi_hop",
    "insufficient",
    "wrong_premise",
    "multi_turn",
    "injection",
}
# "public": public disclosure filings; authored like business material, by a named reviewer.
SOURCE_CATEGORIES = {"synthetic", "business", "public"}
REVIEWERS = {"claude", "codex", "synthetic_fixture"}
MAX_BYTES = 64 * 1024 * 1024


def require(value):
    if not value:
        raise ValueError("QUALITY_MATERIAL_INVALID")


def sha(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def text_sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def private_output(path):
    """Ignored output of this checkout, or of the primary checkout when this is a linked worktree."""
    path = checked_local_path(path)
    roots = {ROOT / "output", main_checkout() / "output"}
    require(any(path.is_relative_to(root) and path != root for root in roots))
    return path


def save(path, value):
    raw = (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()
    require(len(raw) <= MAX_BYTES)
    with path.open("xb") as stream:
        stream.write(raw)


def snapshot_sources(data, *, settings, manifest_sha256, directory):
    require(
        type(data) is dict
        and set(data)
        == {
            "protocol",
            "source_category",
            "authorization_reference",
            "documents",
        }
    )
    require(data["protocol"] == "quality-sources-v1")
    require(data["source_category"] in SOURCE_CATEGORIES)
    # A reference records the scope's provenance; it never grants file access.
    require(text(data["authorization_reference"]) and sha(manifest_sha256))
    documents = keyed(data["documents"])
    paths = {}
    # Complete the path and size checks before any parser, byte read or hash begins.
    for identity, item in documents.items():
        require(set(item) == {"id", "family_id", "path"})
        require(identifier(item["family_id"]) and text(item["path"]))
        paths[identity] = require_source(item["path"], settings)
    require(len(set(paths.values())) == len(paths))
    directory = private_output(directory)
    directory.mkdir(parents=True, exist_ok=False)
    result = dict(
        protocol="quality-source-snapshot-v1",
        source_category=data["source_category"],
        authorization_reference=data["authorization_reference"],
        sources_manifest_sha256=manifest_sha256,
        parser_version=parser_version(settings),
        parser_options=dict(
            max_file_bytes=settings.max_file_bytes,
            max_office_uncompressed_bytes=settings.max_office_uncompressed_bytes,
        ),
        documents=[],
        reference_review="pending",
        limitations=(
            "Text extraction only; no OCR; location is the parser's recorded location."
            if ocr.resolve(settings.ocr) == "off"
            else "Text extraction; PDF pages without a text layer read by OCR "
            f"({ocr.LABELS[ocr.resolve(settings.ocr)]})"
            + (
                ""
                if settings.ocr_tables == "off"
                else ", their tables read into rows (rapid-layout 1.2.1, rapid-table 3.0.2) "
                "and kept only when each row's name and figures share a line"
            )
            + "; location is the parser's recorded location."
        ),
    )
    for identity, item in documents.items():
        path = paths[identity]
        parsed = parse_source(
            path,
            settings=settings,
            reuse_digest=None,
            staging_root=directory / "parser-staging",
        )
        require(sha(parsed["digest"]))
        records = []
        require(type(parsed["records"]) is list and 1 <= len(parsed["records"]) <= 10000)
        for index, record in enumerate(parsed["records"], 1):
            require(text(record.get("text"), MAX_BYTES) and text(record.get("location")))
            page = record.get("page")
            require(page is None or type(page) is int and page >= 1)
            records.append(
                dict(
                    id=f"r{index:05d}",
                    text=record["text"],
                    location=record["location"],
                    page=page,
                    text_sha256=text_sha(record["text"]),
                )
            )
        result["documents"].append(
            dict(
                id=identity,
                family_id=item["family_id"],
                format=path.suffix[1:].lower(),
                original_path=str(path),
                file_sha256=parsed["digest"],
                records=records,
            )
        )
        require(len(json.dumps(result, ensure_ascii=False).encode()) <= MAX_BYTES)
    validate_snapshot(result)
    save(directory / "snapshot.json", result)
    return result


def validate_snapshot(data):
    require(
        type(data) is dict
        and set(data)
        == {
            "protocol",
            "source_category",
            "authorization_reference",
            "sources_manifest_sha256",
            "parser_version",
            "parser_options",
            "documents",
            "reference_review",
            "limitations",
        }
    )
    require(data["protocol"] == "quality-source-snapshot-v1")
    require(data["source_category"] in SOURCE_CATEGORIES)
    require(text(data["authorization_reference"]) and sha(data["sources_manifest_sha256"]))
    require(text(data["parser_version"]) and text(data["limitations"]))
    require(
        type(data["parser_options"]) is dict
        and set(data["parser_options"])
        == {
            "max_file_bytes",
            "max_office_uncompressed_bytes",
        }
    )
    require(all(type(x) is int and x >= 1 for x in data["parser_options"].values()))
    require(data["reference_review"] == "pending")
    documents = keyed(data["documents"])
    for doc in documents.values():
        require(
            set(doc)
            == {
                "id",
                "family_id",
                "format",
                "original_path",
                "file_sha256",
                "records",
            }
        )
        require(
            identifier(doc["family_id"])
            and type(doc["format"]) is str
            and "." + doc["format"] in SUPPORTED
        )
        require(text(doc["original_path"]) and sha(doc["file_sha256"]))
        for record in keyed(doc["records"], maximum=10000).values():
            require(set(record) == {"id", "text", "location", "page", "text_sha256"})
            require(text(record["text"], MAX_BYTES) and text(record["location"]))
            require(record["page"] is None or type(record["page"]) is int and record["page"] >= 1)
            require(record["text_sha256"] == text_sha(record["text"]))
    return documents


def validate_candidates(data, snapshot):
    """Validate provenance/structure, never infer semantic correctness or absence of an answer."""
    documents = validate_snapshot(snapshot)
    require(
        type(data) is dict
        and set(data)
        == {
            "protocol",
            "snapshot_sha256",
            "evidence",
            "cases",
        }
    )
    require(
        data["protocol"] == "quality-candidates-v1" and data["snapshot_sha256"] == digest(snapshot)
    )
    evidence = keyed(data["evidence"]) if data["evidence"] else {}
    require(type(data["evidence"]) is list)
    for item in evidence.values():
        require(
            set(item)
            == {
                "id",
                "document_id",
                "record_id",
                "quote",
                "quote_sha256",
                "start",
                "end",
            }
        )
        require(type(item["document_id"]) is str and item["document_id"] in documents)
        records = keyed(documents[item["document_id"]]["records"], maximum=10000)
        require(type(item["record_id"]) is str and item["record_id"] in records)
        require(text(item["quote"]) and type(item["start"]) is int and type(item["end"]) is int)
        require(item["quote_sha256"] == text_sha(item["quote"]))
        body = records[item["record_id"]]["text"]
        require(0 <= item["start"] < item["end"] <= len(body))
        require(
            unique_quote_span(body[item["start"] : item["end"]], item["quote"])
            == (0, item["end"] - item["start"])
        )
    cases = keyed(data["cases"])
    counts = Counter()
    split_documents, split_families = {}, {}
    for case in cases.values():
        require(
            set(case)
            == {
                "id",
                "family_id",
                "split",
                "kind",
                "question_types",
                "document_ids",
                "document_formats",
                "authoring",
                "turns",
            }
        )
        require(identifier(case["family_id"]) and case["split"] in {"regression", "holdout"})
        require(case["kind"] in {"single", "multi", "injection"})
        require(type(case["question_types"]) is list and case["question_types"])
        require(all(type(t) is str and t in QUESTION_TYPES for t in case["question_types"]))
        refs = case["document_ids"]
        require(
            type(refs) is list and refs and all(type(x) is str and x in documents for x in refs)
        )
        require(len(refs) == len(set(refs)))
        require(case["document_formats"] == sorted({documents[x]["format"] for x in refs}))
        authoring = case["authoring"]
        require(type(authoring) is dict and set(authoring) == {"drafted_by", "cross_checked_by"})
        require(type(authoring["drafted_by"]) is str and authoring["drafted_by"] in REVIEWERS)
        require(
            snapshot["source_category"] == "synthetic"
            or authoring["drafted_by"] in {"claude", "codex"}
        )
        require(
            authoring["cross_checked_by"] is None
            or type(authoring["cross_checked_by"]) is str
            and authoring["cross_checked_by"] in {"claude", "codex"}
            and authoring["cross_checked_by"] != authoring["drafted_by"]
        )
        split = case["split"]
        for value in refs:
            body = "\n".join(r["text"] for r in documents[value]["records"])
            for key in (
                ("document", value),
                ("file", documents[value]["file_sha256"]),
                ("parsed_text", text_sha(body)),
            ):
                require(split_documents.setdefault(key, split) == split)
            require(split_families.setdefault(documents[value]["family_id"], split) == split)
        require(split_families.setdefault(case["family_id"], split) == split)
        turns = keyed(case["turns"])
        require(2 <= len(turns) <= 6 if case["kind"] == "multi" else len(turns) == 1)
        counts[split] += len(turns)
        counts[case["kind"]] += 1
        counts["turns"] += len(turns)
        for turn in turns.values():
            require(
                set(turn)
                == {
                    "id",
                    "question",
                    "expected_statuses",
                    "required_points",
                    "sufficient_evidence_sets",
                    "forbidden_assertions",
                    "absence_scope",
                }
            )
            require(text(turn["question"], 1000))
            require(
                turn["expected_statuses"]
                in (["supported"], ["insufficient"], ["supported", "insufficient"])
            )
            allowed = {e for e, value in evidence.items() if value["document_id"] in refs}
            scope = turn["absence_scope"]
            if scope is not None:
                require(type(scope) is dict and set(scope) == {"document_ids", "review_note"})
                require(scope["document_ids"] == refs and text(scope["review_note"]))
                require(turn["expected_statuses"] == ["insufficient"])
                require("insufficient" in case["question_types"])
            groups = turn["sufficient_evidence_sets"]
            require(type(groups) is list and (bool(groups) or scope is not None))
            for group in groups:
                require(type(group) is list and group and len(set(group)) == len(group))
                require(all(type(e) is str and e in allowed for e in group))
            points = keyed(turn["required_points"])
            for point in points.values():
                require(
                    set(point) == {"id", "text", "support_alternatives", "claim_type", "critical"}
                )
                require(
                    text(point["text"])
                    and point["claim_type"]
                    in {
                        "fact",
                        "inference",
                        "gap",
                        "clarification",
                    }
                )
                require(type(point["critical"]) is bool)
                alternatives = point["support_alternatives"]
                require(type(alternatives) is list)
                require(bool(alternatives) or scope is not None and point["claim_type"] == "gap")
                for group in alternatives:
                    require(type(group) is list and group and len(set(group)) == len(group))
                    require(all(type(e) is str and e in allowed for e in group))
                require(
                    not alternatives
                    or groups
                    and all(
                        any(set(support) <= set(group) for support in alternatives)
                        for group in groups
                    )
                )
                if point["claim_type"] in {"fact", "inference"}:
                    require(turn["expected_statuses"] == ["supported"])
            require(
                type(turn["forbidden_assertions"]) is list
                and all(text(x) for x in turn["forbidden_assertions"])
            )
            require(
                not (
                    {p["text"].strip() for p in points.values()}
                    & {x.strip() for x in turn["forbidden_assertions"]}
                )
            )
    return dict(
        counts,
        cases=len(cases),
        documents=len(documents),
        evidence_units=len(evidence),
        reference_review="pending",
        execution="candidates_registered",
    )


def main(*, diagnostic_stream=None, protocol_stream=None):
    log = RunLog("evaluation", stream=diagnostic_stream)
    parser = LogArgumentParser(log=log, description=__doc__)
    parser.add_argument("operation", choices=("snapshot", "check"))
    parser.add_argument("--sources", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    with redirect_stdout(protocol_stream if protocol_stream is not None else sys.stdout):
        args = parser.parse_args()
    try:
        settings = load_settings(args.config)
        output = private_output(args.output)
        if args.operation == "snapshot":
            require(args.sources is not None and args.snapshot is None and args.dataset is None)
            sources, source_sha = read_json(args.sources, settings)
            value = snapshot_sources(
                sources, settings=settings, manifest_sha256=source_sha, directory=output
            )
            counts = dict(
                execution="sources_registered",
                documents=len(value["documents"]),
                records=sum(len(d["records"]) for d in value["documents"]),
                formats=dict(Counter(d["format"] for d in value["documents"])),
            )
        else:
            require(args.sources is None and args.snapshot is not None and args.dataset is not None)
            snapshot, snapshot_sha = read_json(args.snapshot, settings, maximum_bytes=MAX_BYTES)
            candidates, candidates_sha = read_json(args.dataset, settings, maximum_bytes=MAX_BYTES)
            counts = validate_candidates(candidates, snapshot)
            output.mkdir(parents=True, exist_ok=False)
            save(
                output / "registration.json",
                dict(
                    counts=counts,
                    snapshot_file_sha256=snapshot_sha,
                    candidates_file_sha256=candidates_sha,
                    model_calls=0,
                    acceptance="pending",
                ),
            )
        print(json.dumps(counts, ensure_ascii=False), file=protocol_stream)
        return 0
    except Exception:
        # No original error, path, document name, question, quote or hash reaches the terminal.
        print(
            json.dumps(dict(execution="failed", error_code="QUALITY_PREPARATION_FAILED")),
            file=protocol_stream,
        )
        return 1
