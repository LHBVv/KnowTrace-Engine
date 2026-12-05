"""Public filings evaluation set (#26): corpus manifest, authoring file and frozen inputs.

The set reuses the quality-source-snapshot-v1 / quality-candidates-v1 protocols with
source category ``public``. This module only transforms and validates JSON; it never
downloads, parses or scores anything.
"""

import hashlib
import itertools
import json
import re
from collections import Counter
from datetime import date
from pathlib import Path

from kb_agent.evaluation.common import digest, unique_quote_span
from kb_agent.evaluation.material_preparation import text_sha, validate_candidates

MANIFEST = "public-filings-v1"
AUTHORING = "public-authoring-v1"
FREEZE = "public-baseline-freeze-v1"
VARIANTS = "public-variants-v1"
# multi_hop (v1.5, #91): a second fact is found through the first (the controlling
# shareholder, then its stake); one point per hop, each with its own support.
TYPES = {
    "fact": "fact",
    "table_value": "table_value",
    "cross_period": "cross_period",
    "multi_hop": "multi_hop",
}
# An English name as the filings print it ("CATL", "BYD"): Latin letters, digits, hyphens.
ENGLISH_NAME = re.compile(r"[A-Za-z][A-Za-z0-9-]*")
# A frozen question must mean the same on every run day: nothing relative to today
# (v1.5 colloquial). 上年, 当年 and the like stay allowed: in "2025 年比上年增长多少" they
# are relative to the year the question names, not to the day it runs.
RELATIVE_TIME = re.compile(
    r"去年|今年|前年|明年|上一年|本年度|近一年|最近一年|过去一年|近[两二三四五几]年|"
    r"过去[两二三四五几]年|今年以来|目前|现在|最新"
)


class PublicFilingsError(ValueError):
    pass


def require(value, code):
    if not value:
        raise PublicFilingsError(code)


def sha256_file(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def sources_request(
    manifest, manifest_sha256, corpus_dir, manifest_name="eval/public_filings/manifest.json"
):
    """quality-sources-v1 request for the snapshot tool, after checking every filing's hash.

    ``manifest_name`` is the repository path of the manifest read, quoted in the reference.
    """
    require(manifest.get("protocol") == MANIFEST, "MANIFEST_INVALID")
    documents = []
    for filing in manifest["filings"]:
        path = (Path(corpus_dir) / filing["file"]).resolve()
        require(path.is_file() and sha256_file(path) == filing["sha256"], "CORPUS_MISMATCH")
        documents.append(dict(id=filing["id"], family_id=filing["code"], path=str(path)))
    return dict(
        protocol="quality-sources-v1",
        source_category="public",
        authorization_reference=(
            "Public disclosure filings from cninfo.com.cn listed in "
            f"{manifest_name} (file sha256 {manifest_sha256})"
        ),
        documents=documents,
    )


class EvidenceUnits:
    """Evidence units shared across points and cases, keyed by (document, page, location, quote).

    An item without ``location`` binds to the whole-page text record ("第 N 页"), so a page
    may also carry chart, notes or table-row records. An item with ``location`` binds to that
    parse-specific record; a snapshot whose parser did not produce it simply lacks it, and
    its alternative group is dropped instead of failing the compile.
    """

    def __init__(self, snapshot):
        self.documents = {d["id"]: d for d in snapshot["documents"]}
        self.ids = {}
        self.rows = []
        self.dropped = 0

    def resolve(self, item):
        """(record, span) for one item, or None when its parse-specific record is absent."""
        require(item["doc"] in self.documents, "DOCUMENT_UNKNOWN")
        location, page = item.get("location"), item.get("page")
        if page is None:
            # A document without pages (the #94 market-data DOCX) names its record by its
            # own location ("正文段落 3"); that record must exist, nothing is dropped.
            require(
                type(location) is str and location.strip() and not location.startswith("第 "),
                "LOCATION_INVALID",
            )
            wanted = location
        else:
            if location is not None:
                require(location.startswith(f"第 {page} 页，"), "LOCATION_INVALID")
            wanted = location or f"第 {page} 页"
        records = [
            r
            for r in self.documents[item["doc"]]["records"]
            if r["page"] == page and r["location"] == wanted
        ]
        if not records and location is not None and page is not None:
            return None
        require(len(records) == 1, "PAGE_NOT_UNIQUE")
        span = unique_quote_span(records[0]["text"], item["quote"])
        require(span is not None, "QUOTE_NOT_UNIQUE")
        return records[0], span

    def group(self, items):
        """Unit ids for one alternative group, or None when this snapshot lacks a record."""
        resolved = [self.resolve(item) for item in items]
        if any(value is None for value in resolved):
            self.dropped += 1
            return None
        return [self.locate(item, value) for item, value in zip(items, resolved, strict=True)]

    def locate(self, item, resolved):
        key = (item["doc"], item.get("page"), item.get("location"), item["quote"])
        if key in self.ids:
            return self.ids[key]
        record, span = resolved
        identifier = f"e{len(self.rows) + 1:03d}"
        self.rows.append(
            dict(
                id=identifier,
                document_id=item["doc"],
                record_id=record["id"],
                quote=item["quote"],
                quote_sha256=text_sha(item["quote"]),
                start=span[0],
                end=span[1],
            )
        )
        self.ids[key] = identifier
        return identifier


def _turn(case, evidence, *, turn_id="t1", documents=None):
    """One turn from ``case`` (a single-turn case, or one entry of a multi-turn case's
    ``turns``); a gap is scoped to ``documents``, the whole case's filings."""
    insufficient = case["type"] == "insufficient"
    points, alternatives_per_point = [], []
    for index, point in enumerate(case["answer_points"], 1):
        alternatives = []
        if not insufficient:
            alternatives = [
                units
                for units in (evidence.group(group) for group in point["support"])
                if units is not None
            ]
            require(alternatives, "SUPPORT_UNRESOLVED")
        alternatives_per_point.append(alternatives)
        points.append(
            dict(
                id=f"p{index}",
                text=point["text"],
                support_alternatives=alternatives,
                claim_type="gap" if insufficient else point.get("claim_type", "fact"),
                critical=point.get("critical", True),
            )
        )
    groups = []
    if not insufficient:
        for combination in itertools.product(*alternatives_per_point):
            group = sorted({unit for support in combination for unit in support})
            if group not in groups:
                groups.append(group)
    return dict(
        id=turn_id,
        question=case["question"],
        expected_statuses=["insufficient"] if insufficient else ["supported"],
        required_points=points,
        sufficient_evidence_sets=groups,
        forbidden_assertions=list(case.get("forbidden_assertions", [])),
        absence_scope=(
            dict(
                document_ids=list(documents or case["documents"]),
                review_note=case["absence_note"],
            )
            if insufficient
            else None
        ),
    )


def compile_candidates(authoring, snapshot):
    """authoring (document id + page + verbatim line) -> validated quality-candidates-v1."""
    require(authoring.get("protocol") == AUTHORING, "AUTHORING_INVALID")
    evidence = EvidenceUnits(snapshot)
    cases = []
    for case in authoring["cases"]:
        # A multi-turn case (v1.5, #91) lists its turns, each typed and supported like a
        # single case; the case's types are the turns' types in order, then multi_turn.
        steps: list[dict] = case.get("turns", [case])
        require(isinstance(steps, list) and 1 <= len(steps) <= 6, "TURNS_INVALID")
        require(("turns" in case) == (len(steps) > 1), "TURNS_INVALID")
        types = []
        for step in steps:
            kind = step["type"]
            require(kind in TYPES or kind == "insufficient", "TYPE_UNKNOWN")
            name = "insufficient" if kind == "insufficient" else TYPES[kind]
            if name not in types:
                types.append(name)
        if len(case["documents"]) > 1:
            types.append("cross_document")
        if len(steps) > 1:
            types.append("multi_turn")
        # A case may override the set-wide split; the shared validator keeps every
        # family and document on one side, so a held-out company stays whole.
        split = case.get("split", authoring.get("split", "regression"))
        require(split in {"regression", "holdout"}, "SPLIT_INVALID")
        cases.append(
            dict(
                id=case["id"],
                family_id=case["family_id"],
                split=split,
                kind="multi" if len(steps) > 1 else "single",
                question_types=types,
                document_ids=list(case["documents"]),
                document_formats=sorted(
                    {evidence.documents[d]["format"] for d in case["documents"]}
                ),
                # A case may name its own cross-checker too: v1.4 merges v1.3's cases with
                # batches another reviewer checked (#80), and each keeps its own scope.
                authoring=dict(
                    drafted_by=authoring["drafted_by"],
                    cross_checked_by=case.get(
                        "cross_checked_by", authoring.get("cross_checked_by")
                    ),
                ),
                turns=[
                    _turn(step, evidence, turn_id=f"t{index}", documents=case["documents"])
                    for index, step in enumerate(steps, 1)
                ],
            )
        )
    candidates = dict(
        protocol="quality-candidates-v1",
        snapshot_sha256=digest(snapshot),
        evidence=evidence.rows,
        cases=cases,
    )
    counts = validate_candidates(candidates, snapshot)
    return candidates, dict(counts, alternatives_dropped=evidence.dropped)


def _squash(text):
    return re.sub(r"\s+", "", text)


def validate_variants(variants, candidates, snapshot):
    """Second phrasings of regression cases that change only how a name is written (#3).

    A variant keeps its base case's answer points and evidence and is not one of the set's
    questions. ``english_name`` and ``full_name`` replace the one occurrence of a name in
    the base question with a spelling the base case's own filings print (spaces aside);
    ``case`` repeats an earlier variant of the same case with only the letter case changed.
    ``colloquial`` (v1.5, #91) asks the same thing in everyday words: the program can only
    check that it differs from the base, carries a note on why the points are the same (for
    the cross-checker) and names no relative year; sameness is the reviewers' call.
    """
    require(variants.get("protocol") == VARIANTS, "VARIANTS_INVALID")
    cases = {case["id"]: case for case in candidates["cases"]}
    texts = {
        d["id"]: "\n".join(record["text"] for record in d["records"]) for d in snapshot["documents"]
    }
    seen = {}
    for variant in variants["variants"]:
        require(variant["id"] not in seen and variant["id"] not in cases, "VARIANT_ID_INVALID")
        # Held-out and blind questions keep a single phrasing; a conversation has no
        # single question to rephrase.
        require(
            variant["of"] in cases
            and cases[variant["of"]]["split"] == "regression"
            and cases[variant["of"]]["kind"] == "single",
            "VARIANT_BASE_INVALID",
        )
        base = cases[variant["of"]]
        if variant["kind"] == "colloquial":
            question = variant["question"]
            require(
                type(question) is str
                and 4 <= len(question.strip()) <= 200
                and _squash(question) != _squash(base["turns"][0]["question"])
                and type(variant.get("note")) is str
                and variant["note"].strip(),
                "VARIANT_COLLOQUIAL_INVALID",
            )
            require(not RELATIVE_TIME.search(question), "VARIANT_RELATIVE_TIME")
        elif variant["kind"] == "case":
            pair = variant.get("case_of")
            require(pair in seen and seen[pair]["of"] == variant["of"], "VARIANT_CASE_INVALID")
            other = seen[pair]["question"]
            require(
                variant["question"] != other and variant["question"].lower() == other.lower(),
                "VARIANT_CASE_INVALID",
            )
        else:
            require(variant["kind"] in {"english_name", "full_name"}, "VARIANT_KIND_UNKNOWN")
            old, new = variant["replace"]
            require(
                (variant["kind"] == "english_name") == bool(ENGLISH_NAME.fullmatch(new)),
                "VARIANT_KIND_UNKNOWN",
            )
            question = base["turns"][0]["question"]
            require(
                question.count(old) == 1
                and _squash(question.replace(old, new)) == _squash(variant["question"]),
                "VARIANT_REWRITE_INVALID",
            )
            # Exact spelling; an English name must stand alone ("CAT" is not in "CATL").
            pattern = re.escape(new)
            if variant["kind"] == "english_name":
                pattern = rf"(?<![A-Za-z0-9]){pattern}(?![A-Za-z0-9])"
            require(
                any(re.search(pattern, texts[d]) for d in base["document_ids"]),
                "VARIANT_SPELLING_UNKNOWN",
            )
        seen[variant["id"]] = variant
    kinds = Counter(variant["kind"] for variant in seen.values())
    return dict(variants=len(seen), cases=len({v["of"] for v in seen.values()}), **kinds)


def freeze_record(
    candidates,
    candidates_path,
    snapshot,
    snapshot_path,
    manifest,
    manifest_sha256,
    today=None,
    variants=None,
    variants_path=None,
    sealed=None,
    sealed_path=None,
    sidecars=(),
):
    """Hashes of every frozen input; a baseline run refuses inputs that differ from it.

    ``variants`` adds the writing-variant file checked against this set (#3). ``sealed`` is
    another set's own freeze record (v1.4's blind set, kept off the repository): this record
    then carries its hashes and counts, committing to that set without its questions.
    ``sidecars`` (#102) are files the set is run with but no run reads, recorded by name and
    SHA-256: v1.5's case lists (a JSON array of case IDs; each must be a case of this set,
    once) and its variant-to-base map (a JSON object).
    """
    counts = validate_candidates(candidates, snapshot)
    require(candidates["snapshot_sha256"] == digest(snapshot), "SNAPSHOT_MISMATCH")
    require(manifest.get("protocol") == MANIFEST, "MANIFEST_INVALID")
    record: dict[str, object] = dict(
        protocol=FREEZE,
        frozen_on=(today or date.today()).isoformat(),
        candidates_file_sha256=sha256_file(candidates_path),
        snapshot_sha256=candidates["snapshot_sha256"],
        snapshot_file_sha256=sha256_file(snapshot_path),
        manifest_file_sha256=manifest_sha256,
        filings=len(manifest["filings"]),
        counts=counts,
    )
    if sidecars:
        ids = {case["id"] for case in candidates["cases"]}
        named = {}
        for path in sidecars:
            path = Path(path)
            require(path.name not in named, "SIDECAR_INVALID")
            value = json.loads(path.read_bytes())
            if type(value) is list:
                listed = value
                require(
                    all(type(i) is str for i in listed),
                    "SIDECAR_INVALID",
                )
                require(
                    bool(listed) and len(set(listed)) == len(listed) and set(listed) <= ids,
                    "SIDECAR_INVALID",
                )
            named[path.name] = sha256_file(path)
        record["sidecars"] = named
    if variants is not None:
        record["variants"] = dict(
            file_sha256=sha256_file(variants_path),
            counts=validate_variants(variants, candidates, snapshot),
        )
    if sealed is not None:
        # Its own corpus and record: sealing this set's own record, or a record that
        # already seals another, would prove nothing.
        require(
            type(sealed) is dict
            and sealed.get("protocol") == FREEZE
            and "sealed" not in sealed
            and sealed.get("manifest_file_sha256") not in {None, manifest_sha256},
            "SEALED_INVALID",
        )
        keys = ("frozen_on", "candidates_file_sha256", "snapshot_file_sha256")
        record["sealed"] = dict(
            freeze_file_sha256=sha256_file(sealed_path),
            **{key: sealed[key] for key in keys},
            manifest_file_sha256=sealed["manifest_file_sha256"],
            filings=sealed["filings"],
            counts=sealed["counts"],
        )
    return record


def frozen_inputs(candidates, snapshot, freeze, candidates_file_sha256, snapshot_file_sha256):
    """Bind a run to the freeze record before anything else is read."""
    validate_candidates(candidates, snapshot)
    require(type(freeze) is dict and freeze.get("protocol") == FREEZE, "FREEZE_INVALID")
    require(freeze.get("candidates_file_sha256") == candidates_file_sha256, "INPUT_CHANGED")
    require(freeze.get("snapshot_file_sha256") == snapshot_file_sha256, "INPUT_CHANGED")
    require(
        freeze.get("snapshot_sha256") == candidates["snapshot_sha256"] == digest(snapshot),
        "INPUT_CHANGED",
    )
    return dict(
        protocol=FREEZE,
        candidates_file_sha256=candidates_file_sha256,
        snapshot_file_sha256=snapshot_file_sha256,
        snapshot_sha256=freeze["snapshot_sha256"],
        manifest_file_sha256=freeze.get("manifest_file_sha256"),
    )
