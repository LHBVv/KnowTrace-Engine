"""Frozen input identities and comparable, content-free evaluation summaries."""

import hashlib
import json
import math
import re
from pathlib import Path

from kb_agent.config import ConfigError
from kb_agent.ingestion.paths import checked_source
from kb_agent.model_assets import ROOT


def evaluation_output_root(path: Path) -> Path:
    """Keep repository-local artifacts in output/, before scanning or creating files.

    Check both the supplied path and its resolved target (including existing junctions).
    An explicit directory outside this checkout is also supported. This is not an ACL
    or a guarantee against concurrent filesystem link changes.
    """
    try:
        resolved = path.resolve()
        for root in (ROOT, ROOT.resolve()):
            for candidate in (path, resolved):
                if candidate.is_relative_to(root) and not candidate.is_relative_to(root / "output"):
                    raise ValueError
        return resolved
    except (OSError, RuntimeError, ValueError):
        raise ConfigError("仓库内评测输出必须位于 output 目录（CFG_OUTPUT）") from None


METRICS = ("hit_at_1", "hit_at_3", "hit_at_5", "mrr_at_5")


def main_checkout(root=None):
    """The primary checkout owns ignored data and output; a linked worktree points to it."""
    root = Path(ROOT if root is None else root)
    marker = root / ".git"
    if marker.is_dir():
        return root.resolve()
    if not marker.is_file():
        raise ValueError("EVALUATION_ROOT_INVALID")
    pointer = marker.read_text(encoding="utf-8").strip()
    if not pointer.startswith("gitdir: "):
        raise ValueError("EVALUATION_ROOT_INVALID")
    gitdir = Path(pointer.removeprefix("gitdir: "))
    gitdir = (gitdir if gitdir.is_absolute() else root / gitdir).resolve()
    if gitdir.parent.name != "worktrees" or gitdir.parent.parent.name != ".git":
        raise ValueError("EVALUATION_ROOT_INVALID")
    return gitdir.parent.parent.parent


def digest(value):
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def unique_quote_span(source, quote):
    """Exact contiguous text, with one unambiguous occurrence; no whitespace alignment."""
    if type(source) is not str or type(quote) is not str or not quote.strip():
        return None
    start = source.find(quote)
    if start < 0 or source.find(quote, start + 1) >= 0:
        return None
    return start, start + len(quote)


def read_json(path, settings, *, maximum_bytes=1024 * 1024):
    if type(maximum_bytes) is not int or not 1 <= maximum_bytes <= 64 * 1024 * 1024:
        raise ValueError("Invalid evaluation input bound")
    path = checked_source(path)
    if path.suffix.lower() != ".json":
        raise ValueError("Expected JSON input")
    with path.open("rb") as source:
        raw = source.read(maximum_bytes + 1)
    if len(raw) > maximum_bytes:
        raise ValueError("Evaluation input exceeds limit")

    def invalid(_):
        raise ValueError("Non-finite JSON value")

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    return json.loads(
        raw.decode("utf-8"), parse_constant=invalid, object_pairs_hook=unique
    ), hashlib.sha256(raw).hexdigest()


def retrieval_questions(data, records):
    sources = {r["source_id"] for r in records}
    if not isinstance(data, list) or not 1 <= len(data) <= 1000:
        raise ValueError("Invalid retrieval dataset")
    ids = set()
    questions = []
    for ordinal, item in enumerate(data, 1):
        if (
            not isinstance(item, dict)
            or set(item) != {"id", "query", "kind", "expected_source_ids"}
            or not isinstance(item["id"], str)
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", item["id"])
            or item["id"] in ids
            or not isinstance(item["query"], str)
            or not 1 <= len(item["query"].strip()) <= 4000
            or item["kind"] not in {"paraphrase", "scenario", "unanswerable"}
            or not isinstance(item["expected_source_ids"], list)
            or any(not isinstance(s, str) or s not in sources for s in item["expected_source_ids"])
            or len(set(item["expected_source_ids"])) != len(item["expected_source_ids"])
            or (item["kind"] == "unanswerable") != (not item["expected_source_ids"])
        ):
            raise ValueError("Invalid retrieval case")
        ids.add(item["id"])
        questions.append(
            dict(
                item,
                id=f"q{ordinal:04d}",
                expected=[
                    (r["source_id"], r["location"])
                    for r in records
                    if r["source_id"] in item["expected_source_ids"]
                ],
            )
        )
    return questions


def valid_summary(report):
    if not isinstance(report, dict) or not isinstance(report.get("identity"), dict):
        return False
    rows, values = report.get("questions"), report.get("metrics")
    if not isinstance(rows, list) or not rows or not isinstance(values, dict):
        return False
    ids = set()
    for row in rows:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("id"), str)
            or row["id"] in ids
            or type(row.get("labelled")) is not bool
            or "first_relevant_rank" not in row
            or row.get("kind") not in {"paraphrase", "scenario", "unanswerable", "verbatim_probe"}
        ):
            return False
        ids.add(row["id"])
        rank = row["first_relevant_rank"]
        if rank is not None and (type(rank) is not int or not 1 <= rank <= 5):
            return False
        if not row["labelled"] and (rank is not None or row["kind"] != "unanswerable"):
            return False
    labelled = [r for r in rows if r["labelled"]]
    counts = {
        "questions": len(rows),
        "scored_questions": len(labelled),
        "unanswerable_observations": len(rows) - len(labelled),
    }
    if any(type(values.get(k)) is not int or values[k] != v for k, v in counts.items()):
        return False
    expected = {
        f"hit_at_{k}": round(
            sum(
                r["first_relevant_rank"] is not None and r["first_relevant_rank"] <= k
                for r in labelled
            )
            / len(labelled),
            4,
        )
        if labelled
        else None
        for k in (1, 3, 5)
    }
    expected["mrr_at_5"] = (
        round(
            sum(1 / r["first_relevant_rank"] for r in labelled if r["first_relevant_rank"])
            / len(labelled),
            4,
        )
        if labelled
        else None
    )
    return all(
        values.get(k) == v and (v is None or type(values.get(k)) in (int, float))
        for k, v in expected.items()
    )


def compare(report, baseline, baseline_sha256=None):
    if baseline is None:
        return {"status": "no_baseline"}
    result = {"status": "incompatible", "baseline_sha256": baseline_sha256}
    if not valid_summary(report) or not valid_summary(baseline):
        return result
    keys = ("dataset_sha256", "corpus_sha256", "scoring_protocol", "top_k")
    current, previous = report.get("identity", {}), baseline.get("identity", {})
    if not all(key in current and current[key] == previous.get(key) for key in keys):
        return result
    before, after = baseline.get("metrics", {}), report.get("metrics", {})
    delta = {}
    for name in METRICS:
        a, b = before.get(name), after.get(name)
        if a is None and b is None:
            delta[name] = {"before": None, "after": None, "delta": None}
        elif any(
            type(v) not in (float, int) or not math.isfinite(v) or not 0 <= v <= 1 for v in (a, b)
        ):
            return result
        else:
            delta[name] = {"before": a, "after": b, "delta": round(b - a, 4)}
    previous_rows = baseline.get("questions", [])
    current_rows = report.get("questions", [])
    old = {
        r["id"]: r for r in previous_rows if isinstance(r, dict) and isinstance(r.get("id"), str)
    }
    if len(old) != len(previous_rows) or set(old) != {r["id"] for r in current_rows}:
        return result
    regressions = []
    for row in current_rows:
        if any(row[key] != old[row["id"]][key] for key in ("kind", "labelled")):
            return result
        before_rank, after_rank = (
            old[row["id"]].get("first_relevant_rank"),
            row.get("first_relevant_rank"),
        )
        if any(
            v is not None and (type(v) is not int or not 1 <= v <= 5)
            for v in (before_rank, after_rank)
        ):
            return result
        if (
            row["labelled"]
            and before_rank is not None
            and (after_rank is None or after_rank > before_rank)
        ):
            regressions.append(row["id"])
    result.update(
        status="comparable",
        metrics=delta,
        regressed_cases=regressions,
        experiment_changes=[
            name
            for name in (
                "model_id",
                "model_revision",
                "target_chunk_tokens",
                "nominal_overlap_tokens",
            )
            if report.get(name) != baseline.get(name)
        ],
    )
    return result


def extend_report(report, *, dataset_sha256, records, run_id, baseline=None, baseline_sha256=None):
    report.update(
        schema_version=2,
        run_id=run_id,
        execution="executed",
        identity={
            "dataset_sha256": dataset_sha256,
            "corpus_sha256": digest(records),
            "scoring_protocol": "source-position-at-chunk-rank/v1",
            "top_k": 5,
        },
        mechanical={
            "chunk_structure": "passed"
            if report["chunk_audit"]["structural_checks_passed"]
            else "failed",
            "retrieval": "scored",
            "generation_structure": "not_run",
            "citations": "not_run",
        },
        semantic={"status": "pending", "basis": "retrieval_labels_only"},
        failure_attribution=[
            {"case_id": r["id"], "stage": "undetermined", "code": "TOP5_MISS_CANDIDATES_UNOBSERVED"}
            for r in report["questions"]
            if r["labelled"] and r["first_relevant_rank"] is None
        ],
    )
    if not report["chunk_audit"]["structural_checks_passed"]:
        report["failure_attribution"].append(
            {"stage": "parse", "code": "EXTRACTED_CHUNK_STRUCTURE_FAILED"}
        )
    report["comparison"] = compare(report, baseline, baseline_sha256)
