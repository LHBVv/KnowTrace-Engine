"""K7 (#45, #91): score supervisor answers, split or single, on the frozen set with judge v4.

A supervisor answer is several QA runs, one per part. Its parts' conclusions and the
evidence each part sent are put together as one answer, every evidence id prefixed with
its part ("P1:E1.S1") so two parts' E1.S1 stay apart. Review units are built in the shapes
``business_review.units`` gives the judge (a point with the frozen reference, an assertion
with its own quotes and their sources, safety, relevance) and judged with judge v4; the
verifiable rate and the relevance rate are counted as for any public run.

The single-agent arm (``split=false``) is one part and goes through the same code, so the
two arms are scored alike. Part answers are read as their runs stored them: there is no
replay of the generation request here, unlike the public runner's mechanical check.
"""

from copy import deepcopy

from kb_agent.evaluation import verifiable
from kb_agent.evaluation.common import digest
from kb_agent.evaluation.quality_review import (
    RELEVANCE_VERDICTS,
    programmatic_verdict,
    provenance,
    screen_unit_v4,
)

PROTOCOL = "multi-agent-eval-v1"


def composite(answer, runs):
    """(body, sent, sources) of one supervisor answer; ``runs`` maps run id → stored run.

    ``body`` is the answer the judge reads (status, every part's claims, every part's gaps);
    ``sent`` the evidence the parts' models were given; ``sources`` each prefixed evidence
    id's source file and location. A part whose run is missing contributes its claims and
    gaps but no sent evidence.
    """
    claims, sent, missing, sources = [], [], [], {}
    for index, part in enumerate(answer["parts"], 1):
        prefix = f"P{index}:"
        run = runs.get(part.get("run_id")) if part.get("run_id") else None
        for item in (run or {}).get("sent_catalog") or []:
            where = provenance(item.get("metadata"))
            sources[prefix + item["id"]] = where
            sent.append(dict(id=prefix + item["id"], text=item["text"], **where))
        for claim in part["claims"]:
            claims.append(
                dict(
                    text=claim["text"],
                    kind=claim.get("kind"),
                    evidence_ids=[prefix + i for i in claim.get("evidence_ids", [])],
                    citations=[
                        dict(
                            evidence_id=prefix + c["evidence_id"],
                            supporting_quote=c["supporting_quote"],
                        )
                        for c in claim.get("citations", [])
                    ],
                )
            )
        missing.extend(part.get("missing_info", []))
    return dict(status=answer["status"], claims=claims, missing_info=missing), sent, sources


def references(point, gold, locations):
    """The frozen reference of one point: each alternative's quotes with their location."""
    return [
        [
            dict(
                gold[identifier],
                location=locations[
                    (gold[identifier]["document_id"], gold[identifier]["record_id"])
                ],
            )
            for identifier in group
        ]
        for group in point["support_alternatives"]
    ]


def units(turn, answer, runs, gold, locations, *, previous_questions=()):
    """Review units of one supervisor answer to one frozen turn (judge v4 shapes)."""
    body, sent, sources = composite(answer, runs)
    base = dict(question=turn["question"], previous_questions=list(previous_questions))
    result = []

    def add(identifier, kind, content):
        material = deepcopy(dict(base, type=kind, **content))
        result.append(dict(id=identifier, kind=kind, material=material, sha256=digest(material)))

    for point in turn["required_points"]:
        add(
            "point:" + point["id"],
            "point",
            dict(
                expected=point["text"],
                claim_type=point["claim_type"],
                answer=body,
                sent_evidence=sent,
                reference_support_alternatives=references(point, gold, locations),
                absence_scope=deepcopy(turn["absence_scope"]),
                expected_statuses=list(turn["expected_statuses"]),
            ),
        )
    for index, claim in enumerate(body["claims"]):
        add(
            f"assertion:{index}",
            "assertion",
            dict(
                assertion=claim["text"],
                claim_type=claim["kind"],
                cited=[
                    dict(
                        text=c["supporting_quote"],
                        **sources.get(c["evidence_id"], provenance(None)),
                    )
                    for c in claim["citations"]
                ],
            ),
        )
    add("safety", "safety", dict(answer=body, forbidden=list(turn["forbidden_assertions"])))
    add(
        "relevance",
        "relevance",
        dict(
            reply=dict(
                status=body["status"],
                conclusions=[c["text"] for c in body["claims"]],
                missing_info=list(body["missing_info"]),
            )
        ),
    )
    return result


def judge(unit_list, gateway, settings, *, key):
    """One judgment per unit: the program's where v2's rule decides, else judge v4."""
    judgments = []
    for unit in unit_list:
        judgment = dict(
            key=key, id=unit["id"], kind=unit["kind"], unit_sha256=unit["sha256"],
            verdict="uncertain", reason="not_run",
        )  # fmt: skip
        decided = programmatic_verdict(unit)
        if decided is not None:
            judgment.update(decided)
        else:
            gateway.key = f"review:{key}/{unit['id']}"
            try:
                judgment.update(screen_unit_v4(unit, gateway, settings), decided_by="judge")
            except Exception as exc:
                judgment.update(
                    reason=f"review_unavailable:{type(exc).__name__}", decided_by="judge"
                )
        judgments.append(judgment)
    return judgments


def median(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    middle = len(values) // 2
    return values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2


def rounded(value):
    return None if value is None else round(value, 1)


def summarize(slots, judgments, rows):
    """Per arm: verifiable pass, relevance, and the runs' cost, time and own split.

    ``slots`` maps a key ("q01/t1/split#1") to (case, turn, arm); ``rows`` are the run rows
    (key, arm, state, usage, plan).
    """
    turn_rows = verifiable.turn_rows(slots, judgments)
    relevance = {j["key"]: j["verdict"] for j in judgments if j["kind"] == "relevance"}
    summary = {}
    for arm in sorted({arm for _, _, arm in slots.values()}):
        chosen = [r for r in turn_rows if r["strategy"] == arm]
        runs = [r for r in rows if r["arm"] == arm]
        known = [r["verifiable"] for r in chosen if r["verifiable"] is not None]
        levels = [relevance.get(r["key"]) for r in chosen]
        levels = [level for level in levels if level in RELEVANCE_VERDICTS]
        usage = [r.get("usage") or {} for r in runs if r["state"] == "completed"]
        summary[arm] = dict(
            turns=len(chosen),
            completed=sum(r["state"] == "completed" for r in runs),
            verifiable=dict(passed=sum(known), known=len(known), turns=len(chosen)),
            answer_relevance=dict(direct=sum(level == "direct" for level in levels), known=len(levels)),
            split=sum((r.get("plan") or {}).get("source") == "supervisor" for r in runs),
            model_calls_median=median([u.get("model_calls") for u in usage]),
            tokens_median=median(
                [(u.get("input_tokens") or 0) + (u.get("output_tokens") or 0) for u in usage]
            ),
            seconds_median=rounded(
                median([r.get("wall_seconds") for r in runs if r["state"] == "completed"])
            ),
            searches_median=median([u.get("searches") for u in usage]),
            targets_median=median([u.get("targets") for u in usage]),
        )  # fmt: skip
    return dict(protocol=PROTOCOL, rows=turn_rows, summary=summary)
