"""Frozen business candidates against an existing library: mapping, coverage and metrics.

Business material and every observation stay in the main checkout's ignored storage/output;
this module never starts models or reads source files. Execution lives in
scripts/run_business_baseline.py; semantic scoring stays with the independent reviews.
"""

import hashlib
import math
from collections import Counter
from pathlib import Path

from kb_agent.evaluation.common import digest, main_checkout
from kb_agent.evaluation.material_preparation import validate_candidates
from kb_agent.evaluation.quality_metrics import cost, fraction, memory_binding, summarize
from kb_agent.evaluation.quality_metrics import turn_metrics as quality_turn_metrics
from kb_agent.grounding.support_check import SupportError, resolve_support

EXECUTION = "business-execution-v1"
NO_MEMORY = "none-each-turn-alone"  # the no-memory baseline of multi-turn cases (#10)
EXECUTIONS = {EXECUTION, "public-execution-v1"}  # the public filings set shares these metrics
# v2 adds the point-level recall fields (#67); every v1 field keeps its meaning and value.
# v3 adds context precision (K5) on the same terms.
METRICS = "business-metrics-v3"
FREEZE = "desensitized-baseline-freeze-v1"
VERDICTS = ("direct", "inference", "unsupported", "unknown")


def require(value):
    if not value:
        raise ValueError("BUSINESS_EVALUATION_INVALID")


def _sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def business_output(root=None):
    return main_checkout(root) / "output" / "m3-business"


def frozen_inputs(candidates, snapshot, freeze, candidates_file_sha256):
    """Bind the freeze record, the candidate file bytes and the snapshot before any run."""
    validate_candidates(candidates, snapshot)
    require(type(freeze) is dict and freeze.get("protocol") == FREEZE)
    require(freeze.get("candidates_file_sha256") == candidates_file_sha256)
    require(freeze.get("snapshot_sha256") == candidates["snapshot_sha256"] == digest(snapshot))
    return dict(
        candidates_file_sha256=candidates_file_sha256,
        snapshot_sha256=candidates["snapshot_sha256"],
        freeze_sha256=digest(freeze),
    )


def selected(candidates, split, cases=None):
    """Frozen order within one split; an explicit subset must name existing cases once."""
    require(split in {"regression", "holdout"})
    rows = [(i, c) for i, c in enumerate(candidates["cases"]) if c["split"] == split]
    if cases is not None:
        require(bool(cases) and len(set(cases)) == len(cases))
        require(set(cases) <= {c["id"] for _, c in rows})
        rows = [(i, c) for i, c in rows if c["id"] in set(cases)]
    require(bool(rows))
    return [
        (
            index,
            dict(
                id=case["id"],
                kind=case["kind"],
                turns=[dict(id=t["id"], question=t["question"]) for t in case["turns"]],
            ),
        )
        for index, case in rows
    ]


class RecordMap:
    """Library records to frozen snapshot records by file name and location, text-checked.

    Identical pages (for example two contents slides) share text, so text alone cannot map.
    Pages, PPT objects and PDF table rows are all records, so the library is bounded per
    document like the snapshot itself.

    ``distractors`` (#85) lets the library hold files the snapshot does not: their records
    are kept apart in ``distractors`` (library key -> source file name) and never carry gold
    evidence. Every snapshot record must still be in the library.
    """

    def __init__(self, snapshot, records, *, distractors=False):
        require(type(records) is list and bool(records))
        files = {Path(r.get("source_path", "")).name.casefold() for r in records}
        documents = len(files) if distractors else len(snapshot["documents"])
        require(len(records) <= 10000 * documents)
        names = {}
        for doc in snapshot["documents"]:
            name = Path(doc["original_path"]).name.casefold()
            require(name not in names)
            locations = {}
            for row in doc["records"]:
                locations.setdefault(row["location"], []).append(row)
            names[name] = doc, locations
        self.records, self.library_key, self.distractors = {}, {}, {}
        for record in records:
            require(type(record.get("text")) is str and bool(record["text"]))
            require(type(record.get("location")) is str)
            found = names.get(Path(record["source_path"]).name.casefold())
            if found is None and distractors:
                key = (record["source_id"], record["location"])
                require(key not in self.distractors)
                self.distractors[key] = Path(record["source_path"]).name
                continue
            require(found is not None)
            doc, locations = found
            matches = locations.get(record["location"], [])
            require(len(matches) == 1 and matches[0]["text"] == record["text"])
            key = (record["source_id"], record["location"])
            target = (doc["id"], matches[0]["id"])
            require(key not in self.records and target not in self.library_key)
            self.records[key] = dict(record, document_id=doc["id"], record_id=matches[0]["id"])
            self.library_key[target] = key
        require(len(self.library_key) == sum(len(d["records"]) for d in snapshot["documents"]))

    def distractor_manifest(self):
        """The distractor records' keys and file names (no text), for offline replays (#85)."""
        return [
            dict(source_id=key[0], location=key[1], source_file=name)
            for key, name in sorted(self.distractors.items())
        ]

    def manifest(self):
        """Every library field except page text, plus the snapshot identity and text digest."""
        return [
            {
                **{k: v for k, v in record.items() if k != "text"},
                "text_sha256": _sha(record["text"]),
            }
            for record in self.records.values()
        ]

    @classmethod
    def from_manifest(cls, snapshot, manifest, distractors=None):
        """Rebuild offline: page text comes from the frozen snapshot after a digest check.

        ``distractors`` is a run's ``distractor_manifest()`` (#85): those keys are known to be
        outside the snapshot, so evidence drawn from them is recognised and never covers gold.
        """
        require(type(manifest) is list)
        texts = {(d["id"], r["id"]): r["text"] for d in snapshot["documents"] for r in d["records"]}
        records = []
        for row in manifest:
            text = texts.get((row.get("document_id"), row.get("record_id")))
            require(text is not None and _sha(text) == row.get("text_sha256"))
            hidden = {"document_id", "record_id", "text_sha256"}
            records.append({**{k: v for k, v in row.items() if k not in hidden}, "text": text})
        mapped = cls(snapshot, records)
        require(
            all(
                mapped.records[(r["source_id"], r["location"])]["record_id"] == r["record_id"]
                and mapped.records[(r["source_id"], r["location"])]["document_id"]
                == r["document_id"]
                for r in manifest
            )
        )
        if distractors is not None:
            require(type(distractors) is list)
            for row in distractors:
                require(type(row) is dict and set(row) == {"source_id", "location", "source_file"})
                require(all(type(value) is str and value for value in row.values()))
                key = (row["source_id"], row["location"])
                require(key not in mapped.records and key not in mapped.distractors)
                mapped.distractors[key] = row["source_file"]
        return mapped


class BusinessSources:
    """quality_metrics.Sources over library records, with gold spans from the frozen evidence."""

    def __init__(self, mapping, evidence):
        self.records = mapping.records
        # Distractor records (#85) can be retrieved but cover no gold evidence.
        self.distractors = getattr(mapping, "distractors", {})
        self.gold = {}
        for item in evidence:
            key = mapping.library_key.get((item["document_id"], item["record_id"]))
            require(key is not None)
            require(self.records[key]["text"][item["start"] : item["end"]] == item["quote"])
            self.gold[item["id"]] = (key, item["start"], item["end"])

    def spans(self, rows):
        spans = {}
        for row in rows:
            text, meta = row["text"], row.get("metadata", row.get("source"))
            require(type(text) is str and bool(text) and type(meta) is dict)
            key = (meta["source_id"], meta["location"])
            if key in self.distractors:
                continue
            record = self.records.get(key)
            require(record is not None)
            if "metadata" in row:
                fields = ("doc_id", "document_revision", "position_id", "source_path")
                require(all(meta.get(field) == record[field] for field in fields))
            else:
                require(meta.get("source_type") == "local")
                require(meta.get("record_text_sha256") == _sha(record["text"]))
            body = record["text"]
            if body.count(text) == 1:
                start = body.index(text)
                spans.setdefault(key, []).append((start, start + len(text)))
                continue
            prefix = record.get("context_prefix", "")
            if body.count(text) > 1 and not (prefix and text.startswith(prefix)):
                # A page that prints the same block twice (#91: a prospectus chart): the chunk
                # holds the words of every copy, so it covers each of them.
                start = body.find(text)
                while start != -1:
                    spans.setdefault(key, []).append((start, start + len(text)))
                    start = body.find(text, start + 1)
                continue
            # A long table row's later chunks repeat the row context before their own part.
            require(type(prefix) is str and bool(prefix) and text.startswith(prefix))
            part = text[len(prefix) :]
            require(body.startswith(prefix) and bool(part.strip()))
            require(body.count(part, len(prefix)) == 1)
            start = body.index(part, len(prefix))
            spans.setdefault(key, []).extend([(0, len(prefix)), (start, start + len(part))])
        return spans

    def coverage(self, rows):
        merged = {}
        for key, intervals in self.spans(rows).items():
            joined = []
            for a, b in sorted(set(intervals)):
                if joined and a <= joined[-1][1]:
                    joined[-1] = (joined[-1][0], max(b, joined[-1][1]))
                else:
                    joined.append((a, b))
            merged[key] = joined
        return {
            identifier
            for identifier, (key, start, end) in self.gold.items()
            if any(a <= start and end <= b for a, b in merged.get(key, ()))
        }

    def rank(self, rows, targets, limit):
        require(type(rows) is list and len(rows) <= limit and bool(targets))
        hit, first = set(), None
        for position, row in enumerate(rows, 1):
            matches = self.coverage([row]) & set(targets)
            hit |= matches
            if matches and first is None:
                first = position
        return dict(
            recall=len(hit) / len(targets),
            mrr=1 / first if first else 0,
            hits=sorted(hit),
            first_rank=first,
        )


def turn_view(turn):
    """The fields turn_metrics needs.

    Every listed alternative counts as relevant for the unit-level recall; the required
    points themselves drive the point-level one.
    """
    relevant = {
        identifier
        for point in turn["required_points"]
        for group in point["support_alternatives"]
        for identifier in group
    }
    return dict(
        sufficient_evidence_sets=turn["sufficient_evidence_sets"],
        relevant_evidence_ids=sorted(relevant, key=lambda x: (len(x), x)),
        required_points=turn["required_points"],
    )


def support_verdicts(run):
    """Per-claim verdict counts from the stored receipt; skipped or unreadable is unknown."""
    receipt = run.get("support_check") if type(run) is dict else None
    if receipt is None:
        return None
    counts = Counter()
    for check in receipt["checks"]:
        try:
            require(check.get("state") == "completed")
            counts[resolve_support(check["response"])] += 1
        except (SupportError, ValueError, KeyError, TypeError):
            counts["unknown"] += 1
    return {name: counts[name] for name in VERDICTS}


def slots(candidates, raw):
    """Frozen keys in execution order: frozen case order, strategy order alternating by index."""
    chosen, strategies = raw["selected_case_ids"], raw["strategies"]
    require(type(chosen) is list and bool(chosen) and len(set(chosen)) == len(chosen))
    require(
        type(strategies) is list
        and bool(strategies)
        and len(set(strategies)) == len(strategies)
        and set(strategies) <= {"fixed", "agent"}
    )
    split = [(i, c) for i, c in enumerate(candidates["cases"]) if c["split"] == raw["split"]]
    require(chosen == [c["id"] for _, c in split if c["id"] in set(chosen)])
    result = {}
    for index, case in split:
        if case["id"] not in chosen:
            continue
        for strategy in ("fixed", "agent") if index % 2 == 0 else ("agent", "fixed"):
            if strategy in strategies:
                for turn in case["turns"]:
                    result[f"{case['id']}/{turn['id']}/{strategy}"] = (case, turn, strategy)
    return result


def observations(candidates, raw):
    """Bind every recorded row to its frozen slot, question, run digest, corpus and index."""
    expected = slots(candidates, raw)
    records, owners, requests = {}, {}, set()
    require(type(raw.get("cases")) is list)
    for row in raw["cases"]:
        key = row.get("key")
        require(key in expected and key not in records)
        case, turn, strategy = expected[key]
        require(
            (row["case_id"], row["turn_id"], row["strategy"]) == (case["id"], turn["id"], strategy)
        )
        require(row["state"] in {"completed", "failed", "cancelled", "not_run"})
        require(type(row["requires_restart"]) is bool)
        require(all(c["key"] == key for c in row["calls"]))
        if row["state"] == "not_run":
            require(row["run"] is None and row["calls"] == [] and row["wall_ms"] is None)
        else:
            require(row["request_id"] not in requests)
            requests.add(row["request_id"])
            require(
                type(row["wall_ms"]) in (int, float)
                and math.isfinite(row["wall_ms"])
                and row["wall_ms"] >= 0
            )
            require(row.get("run_sha256") == digest(row["run"]))
            cost(row["calls"], observed=row.get("calls_complete") is True)
            run = row["run"]
            # A run record that never became readable stays unknown, never a pass.
            require(type(run) is dict or row["state"] != "completed")
            if type(run) is dict:
                require(run.get("request_id") == row["request_id"])
                require(run.get("question") == turn["question"])
                require("network_usage" not in run and run.get("qa_mode", strategy) == strategy)
                require(run.get("corpus_id") in (None, raw["library"]["corpus_id"]))
                binding = run.get("retrieval") or run.get("agent_retrieval")
                if binding is not None:
                    require(binding.get("index") == raw["identity"]["embedding_fingerprint"])
                if row["state"] == "completed":
                    require(run.get("state") == "completed")
                    require(run.get("corpus_id") == raw["library"]["corpus_id"])
                if raw.get("evaluation_mode", {}).get("memory") == NO_MEMORY:
                    require("conversation" not in run and "memory" not in run)
                else:
                    memory_binding(row, case, list(records.values()), owners)
        records[key] = row
    require(list(records) == [k for k in expected if k in records])
    return expected, records


def row_metrics(row, case, turn, sources):
    view = turn_view(turn)
    if row is not None and row["run"] is None and row["state"] != "not_run":
        values = quality_turn_metrics(None, view, sources)
        values.update(
            completed=False,
            wall_ms=row["wall_ms"],
            cost=cost(row["calls"], observed=row.get("calls_complete") is True),
        )
    else:
        values = quality_turn_metrics(row, view, sources)
    result = row.get("result") if row is not None and row["state"] == "completed" else None
    status = result.get("status") if type(result) is dict else None
    claims = result.get("claims") if type(result) is dict else None
    values.update(
        kind=case["kind"],
        question_types=case["question_types"],
        expected_statuses=turn["expected_statuses"],
        status=status,
        # #64: a run that marked its supported answer partial did not answer all of a turn
        # that expects "supported"; runs from before the mark carry none and score as before.
        status_match=(
            status in turn["expected_statuses"]
            and not (result.get("partial") is True and turn["expected_statuses"] == ["supported"])
            if status is not None
            else None
        ),
        claims=len(claims) if type(claims) is list else None,
        inference_claims=(
            sum(c.get("kind") == "inference" for c in claims) if type(claims) is list else None
        ),
        support=support_verdicts(row["run"]) if row is not None else None,
    )
    return values


def _status(rows, expected=None):
    return fraction(
        [r["status_match"] for r in rows if expected is None or r["expected_statuses"] == expected]
    )


def _block(rows):
    block = summarize(rows)
    block["status"] = dict(
        overall=_status(rows),
        supported=_status(rows, ["supported"]),
        insufficient=_status(rows, ["insufficient"]),
        either=_status(rows, ["supported", "insufficient"]),
    )
    known = [r["support"] for r in rows if r["support"] is not None]
    block["support"] = dict(
        checked_turns=len(known),
        **{name: sum(v[name] for v in known) for name in VERDICTS},
    )
    claims = [r["claims"] for r in rows if r["claims"] is not None]
    block["claims"] = dict(
        observed_turns=len(claims),
        returned=sum(claims),
        inference=sum(r["inference_claims"] for r in rows if r["inference_claims"] is not None),
    )
    return block


def _groups(rows, field):
    names = sorted(
        {n for r in rows for n in (r[field] if field == "question_types" else [r[field]])}
    )
    result = {}
    for name in names:
        chosen = [
            r for r in rows if name in (r[field] if field == "question_types" else [r[field]])
        ]
        result[name] = dict(
            turns=len(chosen),
            status=_status(chosen),
            evidence_complete=fraction([r["evidence_complete"] for r in chosen]),
            citation_valid=fraction([r["citation_valid"] for r in chosen]),
            point_recall20=fraction([r["point_recall20"] for r in chosen]),
            point_recall5=fraction([r["point_recall5"] for r in chosen]),
            context_precision=fraction([r["context_precision"] for r in chosen]),
        )
    return result


def report(raw, candidates, snapshot):
    """Recompute mechanical metrics offline from one raw run; unknown never counts as a pass."""
    require(type(raw) is dict and raw.get("protocol") in EXECUTIONS)
    require(raw.get("synthetic_only") is False)
    require(raw["inputs"]["snapshot_sha256"] == candidates["snapshot_sha256"] == digest(snapshot))
    sources = BusinessSources(
        RecordMap.from_manifest(snapshot, raw["source_records"], raw.get("distractor_records")),
        candidates["evidence"],
    )
    expected, records = observations(candidates, raw)
    rows = []
    for key, (case, turn, strategy) in expected.items():
        values = row_metrics(records.get(key), case, turn, sources)
        values.update(key=key, case_id=case["id"], turn_id=turn["id"], strategy=strategy)
        rows.append(values)
    complete = (
        raw.get("execution") == "completed"
        and raw.get("frozen_identity_check") == "passed"
        and raw.get("owner_cleanup") == "stopped"
        # Every owned resource must report stopped; a remote model owns no "model" entry.
        and {"worker", "tasks", "library"} <= set(raw.get("cleanup", {}))
        and all(v == "stopped" for v in raw["cleanup"].values())
        and len(records) == len(expected)
        and all(r["state"] != "not_run" and not r["requires_restart"] for r in records.values())
    )
    summary = {}
    for strategy in raw["strategies"]:
        chosen = [r for r in rows if r["strategy"] == strategy]
        summary[strategy] = dict(
            _block(chosen),
            by_kind=_groups(chosen, "kind"),
            by_type=_groups(chosen, "question_types"),
        )
    return dict(
        protocol=METRICS,
        raw_report_sha256=digest(raw),
        inputs=raw["inputs"],
        split=raw["split"],
        support_check=raw["identity"]["support_check"],
        strategies=raw["strategies"],
        execution_complete=complete,
        metric_scope=dict(
            status="returned status within the frozen expected statuses; failures are unknown",
            evidence="gold spans from frozen quotes; answer-absent turns have no evidence metrics",
            recall="recall20/recall5/mrr20/mrr5 count every listed alternative unit as relevant (v1 definition, kept for old runs); only turns with a fixed-retrieval observation, including Agent fallback",
            point_recall="point_recall20/point_recall5/point_mrr20/point_mrr5: one group per required point, hit once the ranked rows (judged row by row) cover all units of one alternative group, the alternative-group rule of evidence_complete; recall = hit points / points with evidence, MRR = first rank at which any point is hit; k=20 is the candidate pool before rerank (at most 20), k=5 the reranked selection; answer-absent turns and turns without an observation are not in the denominator",
            context_precision="evidence items sent to the model (a parent entry with all its segments) that cover any unit of any required point / items sent, macro across turns; turns that sent nothing or have no point with evidence are not in the denominator",
            support="per-claim verdicts from stored receipts; skipped or unreadable is unknown",
            semantic="pending independent review; mechanical metrics only",
        ),
        rows=rows,
        summary=summary,
        semantic_review="pending",
        human_acceptance="pending",
    )
