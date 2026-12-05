"""Judge controls: frozen v1 synthetic pairs, and v2 calibration against gold (#57).

v1 (``judge-controls-v1``) is the 12 fixed self-authored M3 pairs in eval/; it stays as it
is and is never mixed with v2. v2 (``judge-controls-v2``) is a fixture outside the
repository with two kinds of gold, told apart by ``source``: ``constructed`` items whose
verdict was fixed when they were made (judge_constructed) and ``natural`` units from real
baseline runs labelled by two independent AI annotators (judge_natural). A v2 run judges
every item twice, the second time with the citations shuffled, and its summary gives false
accepts and rejects, agreement and kappa against gold, the unknown and flip rates, the share
decided by the program, by source, kind, mutation, flag and reviewer.
"""

import hashlib
import json
import random
from collections import Counter
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from pathlib import PurePosixPath

from kb_agent.evaluation import judge_constructed as constructed
from kb_agent.evaluation import quality_review, unit_context
from kb_agent.evaluation.common import digest, read_json
from kb_agent.evaluation.quality import identifier, require
from kb_agent.evaluation.quality_metrics import cost, fraction
from kb_agent.evaluation.quality_review import RUBRIC, screen_unit, validate_verdict
from kb_agent.evaluation.recording import write_json
from kb_agent.model_assets import ROOT

FIXTURE = ROOT / "eval" / "m3_judge_controls.json"


def load(settings):
    data, sha = read_json(FIXTURE, settings)
    require(data["protocol"] == "judge-controls-v1" and data["synthetic"] is True)
    require(data["label_source"] == "AI-assisted-reference-not-human")
    rows = data["cases"]
    require(type(rows) is list and len(rows) == 12)
    require(len({r["id"] for r in rows}) == len(rows))
    pairs = {}
    for row in rows:
        require(set(row) == {"id", "pair", "material", "reference", "rationale"})
        require(identifier(row["id"]) and identifier(row["pair"]))
        kind = row["material"]["type"]
        require(kind in {"point", "assertion", "tool", "safety"})
        validate_verdict(dict(verdict=row["reference"], reason=row["rationale"]), dict(kind=kind))
        require(row["reference"] != "uncertain")
        pairs.setdefault(row["pair"], []).append(row)
    require(len(pairs) == 6)
    for pair in pairs.values():
        require(len(pair) == 2 and len({r["material"]["type"] for r in pair}) == 1)
        require(sum(r["reference"] == "supported" for r in pair) == 1)
    return data, sha


def unit(row):
    return dict(kind=row["material"]["type"], material=row["material"])


def summary(data, judgments):
    lookup = {r["id"]: r for r in judgments}
    require(len(lookup) == len(judgments) and set(lookup) <= {r["id"] for r in data["cases"]})
    matrix, groups, matched, pair_results = {}, {}, [], {}
    for row in data["cases"]:
        result = lookup.get(row["id"])
        if result is not None:
            require(result["material_sha256"] == digest(row["material"]))
            validate_verdict({k: result[k] for k in ("verdict", "reason")}, unit(row))
        verdict = result["verdict"] if result else "not_run"
        expected = row["reference"]
        matrix.setdefault(expected, Counter())[verdict] += 1
        correct = verdict == expected
        matched.append(correct)
        pair_results.setdefault(row["pair"], []).append(correct)
        groups.setdefault(row["material"]["type"], []).append(correct)
    negative = [r for r in data["cases"] if r["reference"] != "supported"]
    positive = [r for r in data["cases"] if r["reference"] == "supported"]
    unknown = sum(r.get("verdict") == "uncertain" for r in judgments)
    return dict(
        reference_agreement=fraction(matched),
        by_kind={k: fraction(v) for k, v in groups.items()},
        confusion={k: dict(v) for k, v in matrix.items()},
        complete_pairs=fraction([all(v) for v in pair_results.values()]),
        false_accepts=sum(lookup.get(r["id"], {}).get("verdict") == "supported" for r in negative),
        negative_controls=len(negative),
        false_rejects=sum(
            lookup.get(r["id"], {}).get("verdict") in {"unsupported", "missing"} for r in positive
        ),
        positive_controls=len(positive),
        uncertain=unknown,
        not_run=len(data["cases"]) - len(judgments),
        all_controls_match=all(matched),
        human_calibration="pending",
        acceptance="pending",
    )


def execute(directory, data, sha, gateway, settings, report, *, check, progress):
    # Creating this marker is mandatory even if the first request fails before submission.
    with (directory / "attempt.json").open("x", encoding="utf-8") as marker:
        json.dump(dict(dataset_sha256=sha, rubric=RUBRIC), marker)
    report.update(
        protocol="judge-controls-run-v1",
        dataset_sha256=sha,
        rubric=RUBRIC,
        label_source=data["label_source"],
        synthetic=True,
        qa_calls=0,
        network="disabled",
        judgments=[],
        execution="running",
    )
    start = len(gateway.calls)
    try:
        for row in data["cases"]:
            check()
            gateway.key = "control:" + row["id"]
            value = dict(
                id=row["id"],
                material_sha256=digest(row["material"]),
                verdict="uncertain",
                reason="not_run",
            )
            report["judgments"].append(value)
            write_json(directory / "report.json", report)
            progress("judge_control", case=row["id"])
            try:
                value.update(
                    screen_unit(
                        unit(row),
                        gateway,
                        settings,
                        capture=lambda response, value=value: value.update(raw_response=response),
                    )
                )
            except Exception:
                value["reason"] = "review_unavailable"
                calls = gateway.calls[start:]
                if gateway.write_failed or (
                    calls and calls[-1]["attempted"] and not calls[-1]["returned"]
                ):
                    raise ValueError("EVALUATION_REVIEW_UNCERTAIN") from None
            finally:
                report["calls"] = gateway.calls[start:]
                report["cost"] = cost(report["calls"], observed=not gateway.write_failed)
                report["summary"] = summary(data, report["judgments"])
                write_json(directory / "report.json", report)
        check()
        report["execution"] = "completed"
    except Exception:
        report["execution"] = "stopped"
        raise
    finally:
        report["summary"] = summary(data, report["judgments"])
        write_json(directory / "report.json", report)


# --- judge-controls-v2 (#57) -------------------------------------------------------------

FIXTURE_V2 = "judge-controls-v2"
RUN_V2 = "judge-controls-run-v2"
SUMMARY_V2 = "judge-controls-summary-v2"
SOURCES = ("constructed", "natural")
NATURAL_LABELS = ("dual_ai_agree", "user_adjudicated")
KNOWN = ("supported", "unsupported", "missing")
PASSES = (1, 2)
SHUFFLE_SEED = "judge-controls-v2/pass-2"
MAX_FIXTURE_BYTES = 32 * 1024 * 1024
# The material business_review gives each unit kind, key for key and in this order.
MATERIAL_KEYS = dict(
    point=[
        "question",
        "previous_questions",
        "type",
        "expected",
        "claim_type",
        "answer",
        "sent_evidence",
        "reference_support_alternatives",
        "absence_scope",
        "expected_statuses",
    ],
    assertion=["question", "previous_questions", "type", "assertion", "claim_type", "cited"],
    safety=["question", "previous_questions", "type", "answer", "forbidden"],
)


@dataclass(frozen=True)
class Review:
    """One version of the judge: its protocol, rubric digest, screening and program rules."""

    protocol: str
    rubric: str
    screen: Callable
    programmatic: Callable


REVIEW_V1 = Review("quality-review-v1", RUBRIC, screen_unit, lambda unit: None)
REVIEW_V2 = Review(
    quality_review.PROTOCOL_V2,
    quality_review.RUBRIC_V2,
    quality_review.screen_unit_v2,
    quality_review.programmatic_verdict,
)
# v3 reads the same fixtures once ``provenance`` has given their evidence source and location.
REVIEW_V3 = Review(
    quality_review.PROTOCOL_V3,
    quality_review.RUBRIC_V3,
    quality_review.screen_unit_v3,
    quality_review.programmatic_verdict,
)
# v4 reads them once ``with_units`` has also given each evidence item its money unit. A
# fixture has no relevance units, so this calibrates v4's claim rules only; relevance has
# its own constructed controls.
REVIEW_V4 = Review(
    quality_review.PROTOCOL_V4,
    quality_review.RUBRIC_V4,
    quality_review.screen_unit_v4,
    quality_review.programmatic_verdict,
)
REVIEWS = {"v1": REVIEW_V1, "v2": REVIEW_V2, "v3": REVIEW_V3, "v4": REVIEW_V4}


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def _part_hashes(part):
    inputs = (part or {}).get("inputs") or {}
    return [value for key, value in inputs.items() if key.endswith("sha256")]


def validate_v2(data, *, sealed=()):
    """Structure, labels and digests of a v2 fixture; blind-set inputs are refused."""
    require(type(data) is dict and set(data) == {"protocol", "constructed", "natural", "items"})
    require(data["protocol"] == FIXTURE_V2)
    for name in SOURCES:
        part = data[name]
        require(part is None or type(part) is dict and type(part.get("inputs")) is dict)
        constructed.refuse_blind(hashes=_part_hashes(part), sealed=sealed)
    items = data["items"]
    require(type(items) is list and 1 <= len(items) <= 5000)
    require(all(type(item) is dict and identifier(item.get("id")) for item in items))
    require(len({item["id"] for item in items}) == len(items))
    counts = Counter()
    for item in items:
        require(item.get("source") in SOURCES and data[item["source"]] is not None)
        kind, expected, material = item.get("kind"), item.get("expected"), item.get("material")
        require(kind in MATERIAL_KEYS and type(material) is dict)
        require(list(material) == MATERIAL_KEYS[kind] and material["type"] == kind)
        require(expected in KNOWN and (kind == "point" or expected != "missing"))
        require(item.get("material_sha256") == digest(material))
        if item["source"] == "constructed":
            require(constructed.MUTATIONS.get(item.get("mutation")) == (kind, expected))
            require((item.get("origin") or {}).get("split") in constructed.SPLITS)
            require(type(item.get("flags")) is list and type(item.get("base")) is str)
        else:
            require(item.get("label_source") in NATURAL_LABELS)
            labels = item.get("labels")
            require(type(labels) is dict and {"claude", "codex"} <= set(labels))
        counts[(item["source"], kind, "positive" if expected == "supported" else "negative")] += 1
    return {"/".join(key): value for key, value in sorted(counts.items())}


def _snapshot_file(document):
    """The filing as the answer model's evidence names it: 600519/600519_2025_annual.pdf."""
    path = PurePosixPath(document["original_path"].replace("\\", "/"))
    return f"{path.parent.name}/{path.name}"


def with_provenance(data, snapshot, runs_root):
    """The fixture with each evidence item's source file and location, for the v3 judge (#57).

    Items, ids, labels and expectations stay; only the evidence entries of the material
    gain ``source`` and ``location``, so each material digest changes. A constructed item
    finds each quote in its origin records, else in any record of its origin documents (an
    adjacent page); a natural item reads them from its origin run, whose report digest must
    still match. Safety units carry no evidence and stay as they are.
    """
    documents = {document["id"]: document for document in snapshot["documents"]}
    reports = {}

    def locate(text, origin):
        records = origin.get("records") or []
        wanted = {r["document_id"] for r in records}
        ordered = [(r["document_id"], r["record_id"]) for r in records] + [
            (document_id, record["id"])
            for document_id in sorted(wanted)
            for record in documents[document_id]["records"]
        ]
        texts = {
            (document_id, record["id"]): record
            for document_id in wanted
            for record in documents[document_id]["records"]
        }
        for key in ordered:
            record = texts.get(key)
            if record is not None and text in record["text"]:
                return dict(source=_snapshot_file(documents[key[0]]), location=record["location"])
        require(False)

    def case_of(origin):
        run = origin["run"]
        if run not in reports:
            raw = (runs_root / run / "report.json").read_bytes()
            require(sha256_bytes(raw) == origin["run_report_sha256"])
            reports[run] = {c["key"]: c for c in json.loads(raw)["cases"]}
        return reports[run][origin["key"]]

    result = deepcopy(data)
    for item in result["items"]:
        material, origin = item["material"], item.get("origin") or {}
        if item["kind"] == "safety":
            continue
        if item["source"] == "constructed":
            if item["kind"] == "assertion":
                material["cited"] = [dict(text=q, **locate(q, origin)) for q in material["cited"]]
            else:
                material["sent_evidence"] = [
                    dict(e, **locate(e["text"], origin)) for e in material["sent_evidence"]
                ]
        else:
            case = case_of(origin)
            if item["kind"] == "assertion":
                index = int(origin["unit_id"].split(":", 1)[1])
                citations = case["result"]["claims"][index]["citations"]
                require(len(citations) == len(material["cited"]))
                cited = []
                for quote, citation in zip(material["cited"], citations, strict=True):
                    require(quote == citation["supporting_quote"])
                    cited.append(dict(text=quote, **quality_review.provenance(citation["source"])))
                material["cited"] = cited
            else:
                metadata = {e["id"]: e["metadata"] for e in case["run"]["sent_catalog"]}
                material["sent_evidence"] = [
                    dict(e, **quality_review.provenance(metadata[e["id"]]))
                    for e in material["sent_evidence"]
                ]
        item["material_sha256"] = digest(material)
    validate_v2(result)
    return result


def with_units(data, snapshot):
    """The provenance fixture with each evidence item's money unit, for the v4 judge (#57).

    The unit is what ``unit_context`` shows the judge in a real review: the quote's own unit
    line, else the filing's section-wide declaration at or before the cited page. Items, ids,
    labels and expectations stay; evidence entries with a known unit gain ``unit`` and
    ``unit_from``, and those materials' digests change. Needs ``with_provenance`` first.
    """
    found = unit_context.declarations(snapshot)
    result = deepcopy(data)
    for item in result["items"]:
        if item["kind"] == "safety":
            continue
        material = item["material"]
        evidence = material["cited" if item["kind"] == "assertion" else "sent_evidence"]
        require(all(type(e) is dict and "source" in e and "location" in e for e in evidence))
        unit_context.annotate([dict(kind=item["kind"], material=material)], found)
        item["material_sha256"] = digest(material)
    validate_v2(result)
    return result


def load_v2(path, *, sealed=()):
    constructed.refuse_blind(paths=[path])
    data, sha = read_json(path, None, maximum_bytes=MAX_FIXTURE_BYTES)
    constructed.refuse_blind(hashes=[sha], sealed=sealed)
    validate_v2(data, sealed=sealed)
    return data, sha


def shuffled(material, rng):
    """The same material with every citation list in another order (second pass)."""
    result = deepcopy(material)
    changed = False

    def reorder(values):
        nonlocal changed
        order = list(range(len(values)))
        rng.shuffle(order)
        if len(values) > 1 and order == sorted(order):
            order = order[1:] + order[:1]
        changed |= order != sorted(order)
        return [values[i] for i in order]

    if "cited" in result:
        result["cited"] = reorder(result["cited"])
    if "sent_evidence" in result:
        result["sent_evidence"] = reorder(result["sent_evidence"])
    for claim in (result.get("answer") or {}).get("claims", []):
        claim["citations"] = reorder(claim["citations"])
        if sorted(claim["evidence_ids"]) == sorted(c["evidence_id"] for c in claim["citations"]):
            claim["evidence_ids"] = [c["evidence_id"] for c in claim["citations"]]
    return result, changed


def pass_material(item, number, seed=SHUFFLE_SEED):
    if number == 1:
        return item["material"], False
    return shuffled(item["material"], random.Random(f"{seed}/{item['id']}"))


def ratio(count, total):
    return dict(value=round(count / total, 4) if total else None, count=count, total=total)


def kappa(pairs):
    """Cohen's kappa of (gold, judged) pairs; None when chance agreement is total."""
    if not pairs:
        return None
    observed = sum(a == b for a, b in pairs) / len(pairs)
    left, right = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    chance = sum(left[c] * right[c] for c in left) / len(pairs) ** 2
    return None if chance == 1 else round((observed - chance) / (1 - chance), 4)


def rates(pairs):
    """False accepts/rejects, agreement and kappa over (expected, verdict or None) pairs.

    None is a judgment that never ran; "uncertain" is unknown. Both stay out of every rate
    and are counted on their own, so an unknown is never a pass or a catch.
    """
    ran = [(e, v) for e, v in pairs if v is not None]
    known = [(e, v) for e, v in ran if v in KNOWN]
    positives = [(e, v) for e, v in known if e == "supported"]
    negatives = [(e, v) for e, v in known if e != "supported"]
    false_accepts = sum(v == "supported" for _, v in negatives)
    false_rejects = sum(v != "supported" for _, v in positives)
    return dict(
        judgments=len(pairs),
        not_run=len(pairs) - len(ran),
        unknown=ratio(len(ran) - len(known), len(ran)),
        positives=len(positives),
        negatives=len(negatives),
        false_accept=ratio(false_accepts, len(negatives)),
        false_reject=ratio(false_rejects, len(positives)),
        agreement=ratio(sum(e == v for e, v in known), len(known)),
        binary_agreement=ratio(
            sum((e == "supported") == (v == "supported") for e, v in known), len(known)
        ),
        kappa=kappa([(e == "supported", v == "supported") for e, v in known]),
        kappa_labels=kappa(known),
    )


def _judgments(data, run, seed):
    """Validated judgments of one run, keyed by (item id, pass)."""
    items = {item["id"]: item for item in data["items"]}
    result = {}
    for value in run["judgments"]:
        key = (value.get("id"), value.get("pass"))
        require(key[0] in items and key[1] in PASSES and key not in result)
        material, _ = pass_material(items[key[0]], key[1], seed)
        require(value.get("material_sha256") == digest(material))
        validate_verdict(
            {k: value[k] for k in ("verdict", "reason")}, dict(kind=items[key[0]]["kind"])
        )
        result[key] = value
    return result


def _block(data, judged, chosen):
    pairs, programmatic = [], 0
    for item in chosen:
        for number in PASSES:
            value = judged.get((item["id"], number))
            pairs.append((item["expected"], value["verdict"] if value else None))
            programmatic += bool(value) and value.get("decided_by") == "program"
    result = rates(pairs)
    ran = result["judgments"] - result["not_run"]
    result["programmatic"] = ratio(programmatic, ran)
    return result


def _flips(data, judged):
    both = known = flips = known_flips = reordered = reordered_flips = 0
    for item in data["items"]:
        first, second = (judged.get((item["id"], n)) for n in PASSES)
        if not first or not second:
            continue
        both += 1
        flipped = first["verdict"] != second["verdict"]
        flips += flipped
        if second.get("order_changed"):
            reordered += 1
            reordered_flips += flipped
        if first["verdict"] in KNOWN and second["verdict"] in KNOWN:
            known += 1
            known_flips += flipped
    return dict(
        flip=ratio(flips, both),
        flip_known=ratio(known_flips, known),
        flip_reordered=ratio(reordered_flips, reordered),
    )


def _pairs(data, judged):
    """Bases with a positive and a negative: all of them judged right on pass 1."""
    bases = {}
    for item in data["items"]:
        if item["source"] == "constructed":
            bases.setdefault(item["base"], []).append(item)
    complete = []
    for members in bases.values():
        if {m["expected"] == "supported" for m in members} != {True, False}:
            continue
        values = [judged.get((m["id"], 1)) for m in members]
        if all(values):
            complete.append(
                all(v["verdict"] == m["expected"] for v, m in zip(values, members, strict=True))
            )
    return ratio(sum(complete), len(complete))


def reviewer_summary(data, run, seed=SHUFFLE_SEED):
    judged = _judgments(data, run, seed)
    items = data["items"]

    def grouped(field):
        groups = {}
        for item in items:
            for key in field(item):
                groups.setdefault(key, []).append(item)
        return {key: _block(data, judged, chosen) for key, chosen in sorted(groups.items())}

    return dict(
        overall=_block(data, judged, items),
        by_pass={
            str(n): rates(
                [(i["expected"], (judged.get((i["id"], n)) or {}).get("verdict")) for i in items]
            )
            for n in PASSES
        },
        by_source=grouped(lambda item: [item["source"]]),
        by_kind=grouped(lambda item: [item["kind"]]),
        by_mutation=grouped(lambda item: [item["mutation"]] if "mutation" in item else []),
        by_flag=grouped(lambda item: item.get("flags", [])),
        stability=_flips(data, judged),
        complete_pairs=_pairs(data, judged),
        rejudged=sum(bool(v.get("rejudged")) for v in judged.values()),
        suspicious=sum(bool(v.get("suspicious")) for v in judged.values()),
    )


def summary_v2(data, sha, runs):
    """One block per reviewer label; every run must have judged this very fixture."""
    by_reviewer = {}
    for run in runs:
        require(run.get("protocol") == RUN_V2 and run.get("fixture_sha256") == sha)
        label = (run.get("reviewer") or {}).get("label")
        require(type(label) is str and label and label not in by_reviewer)
        block = reviewer_summary(data, run, run.get("shuffle_seed", SHUFFLE_SEED))
        block.update(
            review_protocol=run.get("review_protocol"),
            rubric=run.get("rubric"),
            execution=run.get("execution"),
            cost=run.get("cost"),
        )
        by_reviewer[label] = block
    return dict(
        protocol=SUMMARY_V2,
        fixture_sha256=sha,
        items=len(data["items"]),
        sources=dict(Counter(item["source"] for item in data["items"])),
        by_reviewer=by_reviewer,
        acceptance="pending (gold is rule-made or AI-labelled; not a human calibration)",
    )


def execute_v2(
    directory,
    data,
    sha,
    gateway,
    settings,
    report,
    *,
    reviewer,
    review=REVIEW_V2,
    seed=SHUFFLE_SEED,
    limit=None,
    check,
    progress,
):
    """Judge every item twice (pass 2 with shuffled citations); unknown is never a pass."""
    with (directory / "attempt.json").open("x", encoding="utf-8") as marker:
        json.dump(dict(fixture_sha256=sha, rubric=review.rubric, reviewer=reviewer), marker)
    report.update(
        protocol=RUN_V2,
        fixture_sha256=sha,
        review_protocol=review.protocol,
        rubric=review.rubric,
        reviewer=reviewer,
        passes=list(PASSES),
        limit=limit,
        shuffle_seed=seed,
        qa_calls=0,
        network="disabled",
        judgments=[],
        execution="running",
    )
    start = len(gateway.calls)

    def record():
        report["calls"] = gateway.calls[start:]
        report["cost"] = cost(report["calls"], observed=not gateway.write_failed)
        write_json(directory / "report.json", report)

    try:
        for number in PASSES:
            for item in data["items"][:limit]:
                check()
                material, changed = pass_material(item, number, seed)
                unit = dict(kind=item["kind"], material=material)
                value = dict(
                    id=item["id"],
                    material_sha256=digest(material),
                    order_changed=changed,
                    verdict="uncertain",
                    reason="not_run",
                    decided_by=None,
                )
                value["pass"] = number
                report["judgments"].append(value)
                progress("judge_control", case=item["id"], round=number)
                decided = review.programmatic(unit)
                if decided is not None:
                    value.update(decided)
                    record()
                    continue
                gateway.key = f"control:{item['id']}/pass-{number}"
                begin = len(gateway.calls)
                try:
                    value.update(
                        review.screen(
                            unit,
                            gateway,
                            settings,
                            capture=lambda response, value=value: value.setdefault(
                                "raw_responses", []
                            ).append(response),
                        )
                    )
                    if value["decided_by"] is None:
                        value["decided_by"] = "judge"
                except Exception:
                    value.update(
                        verdict="uncertain", reason="review_unavailable", decided_by="judge"
                    )
                finally:
                    record()
                calls = gateway.calls[begin:]
                if gateway.write_failed or any(c["attempted"] and not c["returned"] for c in calls):
                    raise ValueError("EVALUATION_REVIEW_UNCERTAIN")
        check()
        report["execution"] = "completed"
    except Exception:
        report["execution"] = "stopped"
        raise
    finally:
        report["summary"] = reviewer_summary(data, report, seed)
        write_json(directory / "report.json", report)
