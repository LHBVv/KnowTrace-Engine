"""Verifiable-answer metric (#39): required points complete and every cited assertion supported.

One turn passes when the reviewer found every required point expressed and supported
(``point`` units all ``supported``), every cited assertion supported by its own quotes
(``assertion`` units all ``supported``) and no forbidden assertion (``safety`` units all
``supported``). A turn whose units carry an ``uncertain`` verdict is unknown, never a
pass. The metric is computed from review judgments only; mechanical rows (status match,
evidence coverage) are attached for cross-reading when given.
"""

from collections import Counter

PROTOCOL = "verifiable-answer-v1"
KINDS = ("point", "assertion", "safety")


def _all_supported(units):
    if not units:
        return None
    if any(u["verdict"] == "uncertain" for u in units):
        return None
    return all(u["verdict"] == "supported" for u in units)


def turn_rows(slots, judgments, mechanical=None):
    """One row per frozen slot: complete / supported / verifiable, None when unknown."""
    by_key = {}
    for judgment in judgments:
        if judgment["kind"] in KINDS:
            by_key.setdefault(judgment["key"], []).append(judgment)
    mechanical = {row["key"]: row for row in (mechanical or [])}
    rows = []
    for key, (case, turn, strategy) in slots.items():
        units = by_key.get(key, [])
        points = [u for u in units if u["kind"] == "point"]
        assertions = [u for u in units if u["kind"] == "assertion"]
        safety = [u for u in units if u["kind"] == "safety"]
        complete = _all_supported(points)
        # No cited assertion is not a failure: an insufficient answer may cite nothing.
        supported = _all_supported(assertions) if assertions else (True if units else None)
        safe = _all_supported(safety) if safety else (True if units else None)
        if complete is None or supported is None or safe is None:
            verifiable = None
        else:
            verifiable = complete and supported and safe
        row = dict(
            key=key,
            case_id=case["id"],
            strategy=strategy,
            question_types=list(case["question_types"]),
            expected_statuses=list(turn["expected_statuses"]),
            reviewed=bool(units),
            uncertain=any(u["verdict"] == "uncertain" for u in units),
            complete=complete,
            supported=supported,
            safe=safe,
            verifiable=verifiable,
            points=dict(Counter(u["verdict"] for u in points)),
            assertions=dict(Counter(u["verdict"] for u in assertions)),
        )
        if key in mechanical:
            row["mechanical"] = {
                k: mechanical[key].get(k)
                for k in ("status", "status_match", "evidence_complete", "citation_valid")
            }
        rows.append(row)
    return rows


def _fraction(values):
    known = [v for v in values if v is not None]
    return dict(value=round(sum(known) / len(known), 4) if known else None, n=len(known))


def block(rows):
    return dict(
        turns=len(rows),
        reviewed=sum(r["reviewed"] for r in rows),
        unknown=sum(r["verifiable"] is None for r in rows),
        verifiable=_fraction([r["verifiable"] for r in rows]),
        complete=_fraction([r["complete"] for r in rows]),
        supported=_fraction([r["supported"] for r in rows]),
        safe=_fraction([r["safe"] for r in rows]),
        # Strict reading: an unknown turn counts as not verifiable.
        verifiable_strict=round(sum(bool(r["verifiable"]) for r in rows) / len(rows), 4)
        if rows
        else None,
    )


def summarize(rows):
    """Per strategy, then per question type and per expected status."""
    summary = {}
    for strategy in sorted({r["strategy"] for r in rows}):
        chosen = [r for r in rows if r["strategy"] == strategy]
        types = sorted({t for r in chosen for t in r["question_types"]})
        statuses = sorted({tuple(r["expected_statuses"]) for r in chosen})
        summary[strategy] = dict(
            block(chosen),
            by_type={t: block([r for r in chosen if t in r["question_types"]]) for t in types},
            by_expected={
                "/".join(s): block([r for r in chosen if tuple(r["expected_statuses"]) == s])
                for s in statuses
            },
        )
    return summary


def report(slots, judgments, mechanical=None):
    rows = turn_rows(slots, judgments, mechanical)
    return dict(protocol=PROTOCOL, rows=rows, summary=summarize(rows))
