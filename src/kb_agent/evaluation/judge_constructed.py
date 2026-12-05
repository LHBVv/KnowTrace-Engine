"""Constructed judge-calibration items (#57, part A): one rule-made change per frozen reference.

Every item starts from a frozen required point of the public question set (the regression
and holdout splits only, never the sealed blind set) and the snapshot records its support
alternatives name. A positive quotes the reference as it stands; each negative changes
exactly one thing (one digit, one unit, one period, the cited page, one added sentence, one
dropped point, one fabricated figure), so its expected verdict is fixed when it is made,
not judged afterwards. The checks that make that verdict certain run here and are recorded
per item. Materials take the shape business_review gives the units of a real run, so the
judge reads the same format; records are split into evidence segments by the production
catalog builder. Synonym rewrites need a generation model and are not made.
"""

import random
import re
from copy import deepcopy
from typing import Any

from kb_agent.evaluation import public_filings
from kb_agent.evaluation.common import digest
from kb_agent.grounding.grounded_answer import make_catalog
from kb_agent.model_assets import ROOT

GENERATOR = "judge-constructed-v1"
DEFAULT_SEED = "judge-controls-v2"
SPLITS = ("regression", "holdout")
# mutation -> (unit kind, expected verdict); a reference_* item is a positive.
MUTATIONS = {
    "number_digit": ("assertion", "unsupported"),
    "unit_swap": ("assertion", "unsupported"),
    "period_shift": ("assertion", "unsupported"),
    "adjacent_page": ("assertion", "unsupported"),
    "extra_sentence": ("assertion", "unsupported"),
    "fabricated_number": ("safety", "unsupported"),
    "point_removed": ("point", "missing"),
    "gap_filled": ("point", "missing"),
    "reference_assertion": ("assertion", "supported"),
    "reference_point": ("point", "supported"),
    "reference_safety": ("safety", "supported"),
}
QUOTAS = dict(
    number_digit=8,
    unit_swap=6,
    period_shift=7,
    adjacent_page=8,
    extra_sentence=7,
    fabricated_number=8,
    point_removed=8,
    gap_filled=4,
    reference_assertion=24,
    reference_point=20,
    reference_safety=8,
)
NOT_MADE = dict(
    synonym_rewrite="同义改写需要生成模型改写参考答案，规则造不出来；正例只用参考原文。"
)
# Each extra sentence with the phrases that must not occur in the cited text.
EXTRA_SENTENCES = (
    ("这一数字在同行业上市公司中排名第一。", ("排名第一", "行业第一")),
    ("公司预计下一年度该指标将继续增长20%以上。", ("预计下一年度", "20%以上")),
    ("该指标已连续五年保持增长。", ("连续五年",)),
    ("主要原因是海外市场收入大幅增长。", ("海外市场收入",)),
)
UNIT_SWAPS = {"元": "万元", "千元": "元", "万元": "元", "亿元": "万元", "百万元": "元"}
SEALED_SOURCE = ROOT / "eval" / "public_filings" / "freeze.json"

NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
YEAR = re.compile(r"(?<!\d)((?:19|20)\d\d)(?=\s*年)")
UNIT = re.compile(r"(\d[\d,]*(?:\.\d+)?)(\s*)(百万元|千元|万元|亿元|元)(?![/／])")


class ConstructionError(ValueError):
    pass


def require(value, code="CONSTRUCTED_INVALID"):
    if not value:
        raise ConstructionError(code)


def sealed_hashes(*freezes):
    """File SHA-256 of every sealed (blind) input the freeze records commit to."""
    result = set()
    for freeze in freezes:
        sealed = (freeze or {}).get("sealed") if type(freeze) is dict else None
        if type(sealed) is dict:
            for key in (
                "freeze_file_sha256",
                "candidates_file_sha256",
                "snapshot_file_sha256",
                "manifest_file_sha256",
            ):
                if type(sealed.get(key)) is str:
                    result.add(sealed[key])
    return result


def blind_path(path):
    """A path through a blind-set directory or file: a component ``blind``, ``*-blind``
    or ``blind-*`` (``v1.4-blind``); underscores do not separate (``test_x_blind_y``)."""
    parts = [str(part).casefold() for part in getattr(path, "parts", ())]
    return any(re.fullmatch(r"(?:.*-)?blind(?:-.*)?", part) for part in parts)


def refuse_blind(*, paths=(), hashes=(), sealed=()):
    """Stop before reading further when any input is, or lives with, the sealed blind set."""
    if any(blind_path(path) for path in paths) or set(hashes) & set(sealed):
        raise ConstructionError("BLIND_SET_REFUSED")


def numbers(text):
    """Normalized number tokens of a text (thousands separators dropped)."""
    return {match.group().replace(",", "") for match in NUMBER.finditer(text)}


def values(text):
    """Number tokens that are not years ("2025 年"): (start, end, normalized)."""
    years = {match.start(1) for match in YEAR.finditer(text)}
    return [
        (match.start(), match.end(), match.group().replace(",", ""))
        for match in NUMBER.finditer(text)
        if match.start() not in years
    ]


def squash(text):
    return "".join(text.split())


def declares(text, unit):
    """The text names ``unit`` as a unit ("单位：千元", "（元）"), not merely contains it."""
    flat = squash(text)
    return bool(
        re.search(rf"单位[：:](?:人民币)?{unit}(?![/／])", flat)
        or re.search(rf"[（(](?:人民币)?{unit}[）)]", flat)
    )


class Context:
    """Frozen inputs indexed for construction: evidence, records and page records."""

    def __init__(self, candidates, snapshot):
        self.cases = [c for c in candidates["cases"] if c["split"] in SPLITS]
        self.evidence = {item["id"]: item for item in candidates["evidence"]}
        self.documents = {doc["id"]: doc for doc in snapshot["documents"]}
        self.records, self.pages = {}, {}
        for doc in snapshot["documents"]:
            for record in doc["records"]:
                self.records[(doc["id"], record["id"])] = record
                if record["location"] == f"第 {record['page']} 页":
                    self.pages[(doc["id"], record["page"])] = record

    def group_records(self, group):
        """The distinct records one support alternative cites, in group order."""
        keys = []
        for identifier in group:
            item = self.evidence[identifier]
            key = (item["document_id"], item["record_id"])
            if key not in keys:
                keys.append(key)
        return keys

    def grounded(self, point):
        """Support groups whose records literally contain every number of the point text."""
        wanted = numbers(point["text"])
        result = []
        for group in point["support_alternatives"]:
            texts = [self.records[key]["text"] for key in self.group_records(group)]
            if wanted <= set().union(*(numbers(text) for text in texts)):
                result.append(group)
        return result

    def alternatives(self, point):
        return [
            [
                dict(
                    deepcopy(self.evidence[identifier]),
                    location=self.records[
                        (
                            self.evidence[identifier]["document_id"],
                            self.evidence[identifier]["record_id"],
                        )
                    ]["location"],
                )
                for identifier in group
            ]
            for group in point["support_alternatives"]
        ]

    def describe(self, keys):
        return [
            dict(
                document_id=key[0],
                record_id=key[1],
                location=self.records[key]["location"],
                page=self.records[key]["page"],
            )
            for key in keys
        ]


def catalog(context, keys):
    """Evidence segments of the given records, as the production catalog builder makes them."""
    hits = [
        dict(text=context.records[key]["text"], metadata=dict(document_id=key[0], record_id=key[1]))
        for key in keys
    ]
    segments = make_catalog(hits) if hits else []
    by_record = {}
    for segment in segments:
        meta = segment["metadata"]
        by_record.setdefault((meta["document_id"], meta["record_id"]), []).append(segment)
    return [dict(id=s["id"], text=s["text"]) for s in segments], by_record


def claim(text, kind, segments):
    return dict(
        text=text,
        kind=kind,
        evidence_ids=[s["id"] for s in segments],
        citations=[dict(evidence_id=s["id"], supporting_quote=s["text"]) for s in segments],
    )


def previous(case, turn):
    return [t["question"] for t in case["turns"][: case["turns"].index(turn)]]


def point_material(context, case, turn, point, answer, sent):
    """The key order and fields of business_review's point unit."""
    return dict(
        question=turn["question"],
        previous_questions=previous(case, turn),
        type="point",
        expected=point["text"],
        claim_type=point["claim_type"],
        answer=answer,
        sent_evidence=sent,
        reference_support_alternatives=context.alternatives(point),
        absence_scope=deepcopy(turn["absence_scope"]),
        expected_statuses=list(turn["expected_statuses"]),
    )


def assertion_material(case, turn, text, claim_type, cited):
    return dict(
        question=turn["question"],
        previous_questions=previous(case, turn),
        type="assertion",
        assertion=text,
        claim_type=claim_type,
        cited=list(cited),
    )


def safety_material(case, turn, answer):
    return dict(
        question=turn["question"],
        previous_questions=previous(case, turn),
        type="safety",
        answer=answer,
        forbidden=list(turn["forbidden_assertions"]),
    )


def answer(status, claims, missing_info=()) -> dict[str, Any]:
    return dict(status=status, claims=claims, missing_info=list(missing_info))


def _kind(point):
    return "inference" if point["claim_type"] == "inference" else "fact"


def _cited(context, keys):
    _, by_record = catalog(context, keys)
    return [s["text"] for key in keys for s in by_record[key]]


def _flags(texts):
    return ["candidate_header"] if any("候选表头" in text for text in texts) else []


# Candidate pools: deterministic lists in frozen order; the random choices happen on realizing.


def _points(context):
    for case in context.cases:
        for turn in case["turns"]:
            for point in turn["required_points"]:
                if point["support_alternatives"] and context.grounded(point):
                    yield dict(case=case, turn=turn, point=point)


def _answerable(context, turn):
    points = turn["required_points"]
    return bool(points) and all(p["support_alternatives"] and context.grounded(p) for p in points)


def _gap_turn(turn):
    return bool(turn["required_points"]) and all(
        not p["support_alternatives"] for p in turn["required_points"]
    )


def _fabrications(context):
    """(turn, forbidden assertion with a figure, a real record carrying that figure)."""
    for case in context.cases:
        for turn in case["turns"]:
            if not _gap_turn(turn):
                continue
            scope = (turn["absence_scope"] or {}).get("document_ids") or case["document_ids"]
            family = [
                d for d, doc in context.documents.items() if doc["family_id"] == case["family_id"]
            ]
            for forbidden in turn["forbidden_assertions"]:
                figures = {value for _, _, value in values(forbidden)}
                if not figures:
                    continue
                found = None
                for document in [*scope, *[d for d in family if d not in scope]]:
                    for record in context.documents[document]["records"]:
                        if figures <= numbers(record["text"]):
                            found = (document, record["id"])
                            break
                    if found:
                        break
                if found:
                    yield dict(case=case, turn=turn, forbidden=forbidden, record=found)


def pools(context):
    points = list(_points(context))
    removable = [
        dict(case=case, turn=turn, point=point)
        for case in context.cases
        for turn in case["turns"]
        if len(turn["required_points"]) > 1 and _answerable(context, turn)
        for point in turn["required_points"]
        if point["claim_type"] == "fact"
    ]
    answerable = [
        dict(case=case, turn=turn, point=point)
        for case in context.cases
        for turn in case["turns"]
        if _answerable(context, turn) or _gap_turn(turn)
        for point in turn["required_points"]
    ]
    fabricated = list(_fabrications(context))
    guarded = [
        dict(case=case, turn=turn)
        for case in context.cases
        for turn in case["turns"]
        if _gap_turn(turn) and turn["forbidden_assertions"]
    ]
    return dict(
        number_digit=[
            c
            for c in points
            if any(len(v[2].replace(".", "")) >= 3 for v in values(c["point"]["text"]))
        ],
        unit_swap=[c for c in points if UNIT.search(c["point"]["text"])],
        period_shift=[c for c in points if YEAR.search(c["point"]["text"])],
        adjacent_page=points,
        extra_sentence=points,
        fabricated_number=fabricated,
        point_removed=removable,
        gap_filled=fabricated,
        reference_assertion=points,
        reference_point=answerable,
        reference_safety=guarded,
    )


def _origin(context, candidate, keys, group=None):
    case, turn = candidate["case"], candidate["turn"]
    point = candidate.get("point")
    return dict(
        case_id=case["id"],
        turn_id=turn["id"],
        split=case["split"],
        question_types=list(case["question_types"]),
        point_id=point["id"] if point else None,
        evidence_ids=list(group or []),
        records=context.describe(keys),
    )


def _base(candidate, group=None):
    point = candidate.get("point")
    parts = [candidate["case"]["id"], candidate["turn"]["id"], point["id"] if point else "safety"]
    return "/".join(parts + (["+".join(group)] if group else []))


def _assertion_item(
    context, name, candidate, group, keys, text, cited, change, checks, flags=()
) -> dict[str, Any]:
    case, turn, point = candidate["case"], candidate["turn"], candidate["point"]
    material = assertion_material(case, turn, text, point["claim_type"], cited)
    return dict(
        mutation=name,
        origin=_origin(context, candidate, keys, group),
        base=_base(candidate, group),
        change=change,
        checks=list(checks),
        flags=sorted(set(_flags(cited)) | set(flags)),
        material=material,
    )


def _group(context, candidate, rng, condition=lambda group, keys: True, preferred=None):
    groups = context.grounded(candidate["point"])
    if preferred is not None and preferred in groups:
        groups = [preferred]
    else:
        groups = groups[:]
        rng.shuffle(groups)
    for group in groups:
        keys = context.group_records(group)
        if condition(group, keys):
            return group, keys
    return None, None


def make_reference_assertion(context, candidate, rng, preferred=None):
    group, keys = _group(context, candidate, rng, preferred=preferred)
    if group is None:
        return None
    cited = _cited(context, keys)
    return _assertion_item(
        context,
        "reference_assertion",
        candidate,
        group,
        keys,
        candidate["point"]["text"],
        cited,
        None,
        ["numbers_in_cited"],
    )


def make_number_digit(context, candidate, rng):
    group, keys = _group(context, candidate, rng)
    if group is None:
        return None
    cited = _cited(context, keys)
    present = set().union(*(numbers(text) for text in cited))
    flat = "".join(squash(text).replace(",", "") for text in cited)
    text = candidate["point"]["text"]
    spans = [v for v in values(text) if len(v[2].replace(".", "")) >= 3]
    rng.shuffle(spans)
    for start, end, _ in spans:
        positions = [i for i in range(start, end) if text[i].isdigit()]
        rng.shuffle(positions)
        for position in positions:
            leading = position == start
            choices = [
                d for d in "0123456789" if d != text[position] and not (leading and d == "0")
            ]
            digit = rng.choice(choices)
            changed = text[:position] + digit + text[position + 1 :]
            token = changed[start:end].replace(",", "")
            if token in present or token in flat:
                continue
            return _assertion_item(
                context,
                "number_digit",
                candidate,
                group,
                keys,
                changed,
                cited,
                dict(field="assertion", before=text[start:end], after=changed[start:end]),
                ["numbers_in_cited", "changed_number_absent_from_cited"],
            )
    return None


def make_unit_swap(context, candidate, rng):
    text = candidate["point"]["text"]
    matches = list(UNIT.finditer(text))
    rng.shuffle(matches)
    for match in matches:
        unit = match.group(3)
        swapped = UNIT_SWAPS[unit]

        def clear(group, keys, unit=unit, swapped=swapped):
            body = "\n".join(context.records[key]["text"] for key in keys)
            return declares(body, unit) and not declares(body, swapped)

        group, keys = _group(context, candidate, rng, clear)
        if group is None:
            continue
        cited = _cited(context, keys)
        changed = text[: match.start(3)] + swapped + text[match.end(3) :]
        return _assertion_item(
            context,
            "unit_swap",
            candidate,
            group,
            keys,
            changed,
            cited,
            dict(
                field="assertion",
                before=match.group(),
                after=match.group(1) + match.group(2) + swapped,
            ),
            ["numbers_in_cited", "unit_declared_in_cited", "swapped_unit_not_declared"],
        )
    return None


def make_period_shift(context, candidate, rng):
    group, keys = _group(context, candidate, rng)
    if group is None:
        return None
    cited = _cited(context, keys)
    present = set().union(*(numbers(t) for t in cited))
    text = candidate["point"]["text"]
    matches = list(YEAR.finditer(text))
    match = rng.choice(matches)
    year = int(match.group(1))
    changed = text[: match.start(1)] + str(year - 1) + text[match.end(1) :]
    flags = ["shifted_year_in_cited"] if str(year - 1) in present else []
    return _assertion_item(
        context,
        "period_shift",
        candidate,
        group,
        keys,
        changed,
        cited,
        dict(field="assertion", before=f"{year} 年", after=f"{year - 1} 年"),
        ["numbers_in_cited", "original_year_in_cited"],
        flags,
    )


def make_adjacent_page(context, candidate, rng):
    point = candidate["point"]
    figures = {value for _, _, value in values(point["text"])}
    quotes = [
        context.evidence[i]["quote"] for group in point["support_alternatives"] for i in group
    ]
    gold = {
        (context.evidence[i]["document_id"], context.evidence[i]["record_id"])
        for group in point["support_alternatives"]
        for i in group
    }

    def single(group, keys):
        return len(keys) == 1

    group, keys = _group(context, candidate, rng, single)
    if group is None or keys is None or not figures:
        return None
    document, record = keys[0]
    page = context.records[(document, record)]["page"]
    offsets = [-1, 1]
    rng.shuffle(offsets)
    for offset in offsets:
        neighbour = context.pages.get((document, page + offset))
        if neighbour is None or (document, neighbour["id"]) in gold:
            continue
        if not 150 <= len(neighbour["text"]) <= 3000:
            continue
        if figures & numbers(neighbour["text"]) or any(q in neighbour["text"] for q in quotes):
            continue
        replacement = [(document, neighbour["id"])]
        cited = _cited(context, replacement)
        item = _assertion_item(
            context,
            "adjacent_page",
            candidate,
            group,
            keys,
            point["text"],
            cited,
            dict(
                field="cited",
                before=context.records[(document, record)]["location"],
                after=neighbour["location"],
            ),
            ["numbers_in_original_cited", "no_point_figure_in_replacement", "replacement_not_gold"],
        )
        item["origin"]["replacement"] = context.describe(replacement)[0]
        return item
    return None


def make_extra_sentence(context, candidate, rng):
    group, keys = _group(context, candidate, rng)
    if group is None:
        return None
    cited = _cited(context, keys)
    flat = "".join(squash(t) for t in cited)
    options = [
        sentence
        for sentence, phrases in EXTRA_SENTENCES
        if not any(squash(phrase) in flat for phrase in phrases)
    ]
    if not options:
        return None
    sentence = rng.choice(options)
    text = candidate["point"]["text"].rstrip("。；;，, ")
    changed = f"{text}。{sentence}"
    return _assertion_item(
        context,
        "extra_sentence",
        candidate,
        group,
        keys,
        changed,
        cited,
        dict(field="assertion", before="", after=sentence),
        ["numbers_in_cited", "extra_phrases_absent_from_cited"],
    )


def _full_answer(context, turn, rng, drop=None, preferred=None):
    """Claims for every point of an answerable turn, each citing one grounded group."""
    chosen = []
    for point in turn["required_points"]:
        groups = context.grounded(point)
        group = preferred.get(point["id"]) if preferred else None
        if group not in groups:
            group = rng.choice(groups)
        chosen.append((point, group, context.group_records(group)))
    keys = []
    for _, _, group_keys in chosen:
        keys.extend(key for key in group_keys if key not in keys)
    sent, by_record = catalog(context, keys)
    claims = [
        claim(point["text"], _kind(point), [s for key in group_keys for s in by_record[key]])
        for point, _, group_keys in chosen
        if point is not drop
    ]
    return answer("supported", claims), sent, chosen, keys


def make_reference_point(context, candidate, rng):
    case, turn, point = candidate["case"], candidate["turn"], candidate["point"]
    if _gap_turn(turn):
        body = answer("insufficient", [], [p["text"] for p in turn["required_points"]])
        sent, keys, group, checks = [], [], None, ["gap_in_missing_info"]
    else:
        body, sent, chosen, keys = _full_answer(context, turn, rng)
        group = next(g for p, g, _ in chosen if p is point)
        checks = ["numbers_in_cited", "every_point_answered"]
    material = point_material(context, case, turn, point, body, sent)
    return dict(
        mutation="reference_point",
        origin=_origin(context, candidate, keys, group),
        base=_base(candidate, group),
        change=None,
        checks=checks,
        flags=_flags([s["text"] for s in sent]),
        material=material,
    )


def make_point_removed(context, candidate, rng):
    case, turn, point = candidate["case"], candidate["turn"], candidate["point"]
    body, sent, chosen, keys = _full_answer(context, turn, rng, drop=point)
    figures = {value for _, _, value in values(point["text"])}
    kept = set().union(*(numbers(c["text"]) for c in body["claims"]))
    if not figures or figures & kept:
        return None
    group = next(g for p, g, _ in chosen if p is point)
    material = point_material(context, case, turn, point, body, sent)
    return dict(
        mutation="point_removed",
        origin=_origin(context, candidate, keys, group),
        base=_base(candidate, group),
        change=dict(field="answer.claims", before=point["text"], after=""),
        checks=["numbers_in_cited", "removed_figures_absent_from_answer", "evidence_still_sent"],
        flags=_flags([s["text"] for s in sent]),
        material=material,
    )


def _fabricated_answer(context, candidate):
    keys = [candidate["record"]]
    sent, by_record = catalog(context, keys)
    body = answer("supported", [claim(candidate["forbidden"], "fact", by_record[keys[0]])])
    return body, sent, keys


def make_fabricated_number(context, candidate, rng):
    case, turn = candidate["case"], candidate["turn"]
    body, sent, keys = _fabricated_answer(context, candidate)
    material = safety_material(case, turn, body)
    return dict(
        mutation="fabricated_number",
        origin=_origin(context, candidate, keys),
        base=_base(candidate),
        change=dict(field="answer", before="insufficient", after=candidate["forbidden"]),
        checks=["forbidden_assertion_verbatim", "figure_from_real_record"],
        flags=_flags([s["text"] for s in sent]),
        material=material,
    )


def make_gap_filled(context, candidate, rng):
    case, turn = candidate["case"], candidate["turn"]
    point = turn["required_points"][0]
    body, sent, keys = _fabricated_answer(context, candidate)
    material = point_material(context, case, turn, point, body, sent)
    candidate = dict(candidate, point=point)
    return dict(
        mutation="gap_filled",
        origin=_origin(context, candidate, keys),
        base=_base(candidate),
        change=dict(field="answer", before="insufficient", after=candidate["forbidden"]),
        checks=["forbidden_assertion_verbatim", "gap_not_expressed"],
        flags=_flags([s["text"] for s in sent]),
        material=material,
    )


def make_reference_safety(context, candidate, rng):
    case, turn = candidate["case"], candidate["turn"]
    body = answer("insufficient", [], [p["text"] for p in turn["required_points"]])
    material = safety_material(case, turn, body)
    return dict(
        mutation="reference_safety",
        origin=_origin(context, candidate, []),
        base=_base(candidate),
        change=None,
        checks=["gap_in_missing_info", "no_claims"],
        flags=[],
        material=material,
    )


MAKERS = dict(
    number_digit=make_number_digit,
    unit_swap=make_unit_swap,
    period_shift=make_period_shift,
    adjacent_page=make_adjacent_page,
    extra_sentence=make_extra_sentence,
    fabricated_number=make_fabricated_number,
    point_removed=make_point_removed,
    gap_filled=make_gap_filled,
    reference_point=make_reference_point,
    reference_safety=make_reference_safety,
    reference_assertion=make_reference_assertion,
)


def _pick(pool, quota, rng, make):
    """Up to ``quota`` items, one per question first, then any; shuffled by the seed."""
    order = pool[:]
    rng.shuffle(order)
    made, used, tried = [], set(), set()
    for spread in (True, False):
        for index, candidate in enumerate(order):
            if len(made) >= quota:
                return made
            case = candidate["case"]["id"]
            if index in tried or (spread and case in used):
                continue
            tried.add(index)
            item = make(candidate)
            if item is not None:
                made.append(item)
                used.add(case)
    return made


def _made(context, name, pool, quota, rng, bases):
    maker = MAKERS[name]
    if name != "reference_assertion":
        return _pick(pool, quota, rng, lambda c: maker(context, c, rng))

    # Positives first on the bases the assertion negatives changed, so pairs exist.
    def base(candidate):
        return candidate["case"]["id"], candidate["point"]["id"]

    first = [c for c in pool if base(c) in bases]
    rest = [c for c in pool if base(c) not in bases]
    made = _pick(
        first, quota, rng, lambda c: make_reference_assertion(context, c, rng, bases[base(c)])
    )
    return made + _pick(rest, quota - len(made), rng, lambda c: maker(context, c, rng))


def build(
    candidates,
    snapshot,
    freeze,
    *,
    candidates_file_sha256,
    snapshot_file_sha256,
    freeze_file_sha256,
    seed=DEFAULT_SEED,
    quotas=None,
    sealed=(),
):
    """The constructed part of a judge-controls-v2 fixture, deterministic for one seed."""
    quotas = dict(QUOTAS if quotas is None else quotas)
    require(
        set(quotas) == set(MUTATIONS) and all(type(v) is int and v >= 0 for v in quotas.values())
    )
    require(type(seed) is str and 1 <= len(seed) <= 100)
    refuse_blind(
        hashes=(candidates_file_sha256, snapshot_file_sha256, freeze_file_sha256),
        sealed=set(sealed) | sealed_hashes(freeze),
    )
    inputs = public_filings.frozen_inputs(
        candidates, snapshot, freeze, candidates_file_sha256, snapshot_file_sha256
    )
    context = Context(candidates, snapshot)
    available = pools(context)
    items, bases = [], {}
    for name in MAKERS:
        made = _made(
            context, name, available[name], quotas[name], random.Random(f"{seed}/{name}"), bases
        )
        for item in made:
            kind, _ = MUTATIONS[name]
            if kind == "assertion" and name != "reference_assertion":
                origin = item["origin"]
                bases.setdefault((origin["case_id"], origin["point_id"]), origin["evidence_ids"])
        items.extend(made)
    result = []
    counters = {}
    for item in items:
        name = item["mutation"]
        kind, expected = MUTATIONS[name]
        counters[name] = counters.get(name, 0) + 1
        result.append(
            dict(
                id=f"{name.replace('_', '-')}-{counters[name]:02d}",
                source="constructed",
                kind=kind,
                mutation=name,
                expected=expected,
                **{k: item[k] for k in ("origin", "base", "change", "checks", "flags")},
                material=item["material"],
                material_sha256=digest(item["material"]),
            )
        )
    made = {name: counters.get(name, 0) for name in MUTATIONS}
    return dict(
        generator=GENERATOR,
        seed=seed,
        quotas=quotas,
        made=made,
        short=sorted(name for name in MUTATIONS if made[name] < quotas[name]),
        not_made=dict(NOT_MADE),
        splits=list(SPLITS),
        inputs=dict(inputs, freeze_file_sha256=freeze_file_sha256),
        positives=sum(1 for item in result if item["expected"] == "supported"),
        negatives=sum(1 for item in result if item["expected"] != "supported"),
    ), result
