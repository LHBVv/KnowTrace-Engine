"""Natural judge-calibration items (#57, part B): real units, two blind AI labels, user tiebreak.

Units come from finished public baseline runs, exactly as the judge sees them
(business_review.units), stratified by unit kind and the case's primary question type. Units
the program decides (a safety unit with no forbidden assertion) are counted, never sampled.
No judge verdict is read: the sampler never opens a run's review file. Each annotator gets
its own blind packet (unit material and where every cited text sits: document, page,
location); the two receipts are merged afterwards. A unit both label the same becomes gold;
a disagreement goes to the user with page and source lines, and stays out of the gold
unless the user decides it. Labelling itself happens outside this module.
"""

import random
from collections import Counter
from copy import deepcopy

from kb_agent.evaluation import business_review, public_filings
from kb_agent.evaluation import judge_constructed as constructed
from kb_agent.evaluation.common import digest
from kb_agent.evaluation.public_recording import EXECUTION
from kb_agent.evaluation.quality_metrics import mechanical
from kb_agent.evaluation.quality_review import (
    PROMPT_V2,
    PROTOCOL_V2,
    programmatic_verdict,
    validate_verdict,
)

SAMPLER = "judge-natural-v1"
BLIND = "judge-natural-blind-v1"
RECEIPT = "judge-natural-receipt-v1"
DISAGREEMENTS = "judge-natural-disagreements-v1"
ADJUDICATION = "judge-natural-adjudication-v1"
ANNOTATORS = ("claude", "codex")
KINDS = ("point", "assertion", "safety")
KNOWN = ("supported", "unsupported", "missing")
DEFAULT_SEED = "judge-controls-v2/natural"
KIND_QUOTAS = dict(point=40, assertion=45, safety=15)
MINIMUM_PER_STRATUM = 2
SOURCE_LINES = 6
# A case labelled cross_period and cross_document is sampled as cross_document, and so on.
TYPE_PRIORITY = ("insufficient", "cross_document", "cross_period", "table_value", "fact")
INSTRUCTIONS = """独立标注：不参考任何评委结论，也不看另一位标注者的回执；本材料不含评委判定。
每个单元按 guide 的定义只填 verdict（supported、unsupported、missing、uncertain；missing 只用于 point）与 reason（300 字以内）。
material 与评委看到的完全相同；sources 写明每段所引原文所在的文件、页码与位置，需要时打开原文件该页核对。
拿不准就写 uncertain，不要猜；不要修改 material，也不要增删条目。"""


class NaturalError(ValueError):
    pass


def require(value, code="NATURAL_INVALID"):
    if not value:
        raise NaturalError(code)


def primary_type(case):
    """The stratum type: the hardest type the case carries (TYPE_PRIORITY), else its first."""
    types = case["question_types"]
    return next((t for t in TYPE_PRIORITY if t in types), types[0])


def frozen(candidates, snapshot, freeze, hashes, sealed):
    """The frozen inputs every sampled run must carry; sealed blind-set files are refused."""
    constructed.refuse_blind(hashes=list(hashes.values()), sealed=sealed)
    return public_filings.frozen_inputs(
        candidates, snapshot, freeze, hashes["candidates"], hashes["snapshot"]
    )


def load_run(directory, raw, candidates, snapshot, inputs, hashes, sealed):
    """One finished run bound to the frozen inputs; blind runs are refused."""
    constructed.refuse_blind(paths=[directory])
    require(raw.get("protocol") == EXECUTION and raw.get("execution") == "completed", "RUN")
    constructed.refuse_blind(
        hashes=[v for k, v in (raw.get("inputs") or {}).items() if k.endswith("sha256")],
        sealed=sealed,
    )
    require({k: raw["inputs"].get(k) for k in inputs} == inputs, "INPUT_CHANGED")
    data, sources, slots, records = business_review.context(
        candidates,
        hashes["candidates"],
        raw,
        snapshot=snapshot,
        snapshot_file_sha256=hashes["snapshot"],
    )
    return data, sources, slots, records


def _lines(text, statement):
    wanted = constructed.numbers(statement)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    hits = [line for line in lines if constructed.numbers(line) & wanted]
    return (hits or lines)[:SOURCE_LINES]


def bindings(unit, row, sources, pages):
    """Where each text the unit cites sits: evidence id, document, page, location, lines."""
    run = row["run"]
    catalog = {entry["id"]: entry for entry in run.get("sent_catalog", [])}
    material = unit["material"]
    if unit["kind"] == "assertion":
        answer = mechanical(run, sources)["answer"] or {}
        index = int(unit["id"].split(":", 1)[1])
        ids = [c["evidence_id"] for c in answer["claims"][index]["citations"]]
        statement = material["assertion"]
    elif unit["kind"] == "point":
        ids = [entry["id"] for entry in material["sent_evidence"]]
        statement = (
            material["expected"] + "\n" + "\n".join(c["text"] for c in material["answer"]["claims"])
        )
    else:
        ids = [
            c["evidence_id"] for claim in material["answer"]["claims"] for c in claim["citations"]
        ]
        statement = "\n".join(
            [*material["forbidden"], *(c["text"] for c in material["answer"]["claims"])]
        )
    result = []
    for identifier in dict.fromkeys(ids):
        entry = catalog.get(identifier)
        if entry is None:
            result.append(dict(evidence_id=identifier, document_id=None))
            continue
        meta = entry["metadata"]
        record = sources.records.get((meta.get("source_id"), meta.get("location")))
        document = (record or {}).get("document_id")
        result.append(
            dict(
                evidence_id=identifier,
                document_id=document,
                record_id=(record or {}).get("record_id"),
                location=meta.get("location"),
                page=pages.get((document, (record or {}).get("record_id"))),
                lines=_lines(entry["text"], statement),
            )
        )
    return result


def population(runs, pages):
    """Every judge-bound unit of the runs (deduplicated by material) and the census."""
    census = Counter()
    units, seen = [], {}
    for run in runs:
        _, sources, slots, records = run["context"]
        for key, (case, turn, strategy) in slots.items():
            row = records.get(key)
            for unit in business_review.units(case, turn, row, sources):
                if unit["kind"] not in KINDS:
                    continue
                census[f"{unit['kind']}/all"] += 1
                if programmatic_verdict(unit) is not None:
                    census[f"{unit['kind']}/program"] += 1
                    continue
                census[f"{unit['kind']}/judge"] += 1
                if unit["sha256"] in seen:
                    census[f"{unit['kind']}/duplicate"] += 1
                    continue
                seen[unit["sha256"]] = True
                units.append(
                    dict(
                        unit=unit,
                        stratum=f"{unit['kind']}/{primary_type(case)}",
                        case_id=case["id"],
                        origin=dict(
                            run=run["label"],
                            run_report_sha256=run["report_sha256"],
                            key=key,
                            unit_id=unit["id"],
                            unit_sha256=unit["sha256"],
                            case_id=case["id"],
                            turn_id=turn["id"],
                            split=case["split"],
                            strategy=strategy,
                            question_types=list(case["question_types"]),
                        ),
                        sources=bindings(unit, row, sources, pages),
                    )
                )
    total = sum(census[f"{kind}/all"] for kind in KINDS)
    program = sum(census[f"{kind}/program"] for kind in KINDS)
    return units, dict(
        counts=dict(sorted(census.items())),
        units=total,
        program=program,
        program_share=round(program / total, 4) if total else None,
    )


def allocate(sizes, quota, minimum=MINIMUM_PER_STRATUM):
    """Per stratum count within ``quota``: a floor of ``minimum`` (larger strata first), the
    rest proportional to what each has left, largest remainder first; never more than a
    stratum holds."""
    budget = max(0, min(quota, sum(sizes.values())))
    result = dict.fromkeys(sizes, 0)
    for name in sorted(sizes, key=lambda n: (-sizes[n], n)):
        result[name] = min(sizes[name], minimum, budget - sum(result.values()))
    left = budget - sum(result.values())
    spare = {name: sizes[name] - result[name] for name in sizes}
    pool = sum(spare.values())
    if left > 0 and pool:
        shares = {name: left * spare[name] / pool for name in sizes}
        for name in sizes:
            result[name] += int(shares[name])
        order = sorted(sizes, key=lambda n: (-(shares[n] - int(shares[n])), n))
        index = 0
        while sum(result.values()) < budget:
            name = order[index % len(order)]
            if result[name] < sizes[name]:
                result[name] += 1
            index += 1
    return result


def sample(units, seed=DEFAULT_SEED, quotas=None):
    """Stratified by kind and primary question type; within a stratum, cases take turns."""
    quotas = dict(KIND_QUOTAS if quotas is None else quotas)
    strata = {}
    for value in units:
        strata.setdefault(value["stratum"], []).append(value)
    chosen = []
    for kind in KINDS:
        names = sorted(name for name in strata if name.startswith(kind + "/"))
        counts = allocate({name: len(strata[name]) for name in names}, quotas.get(kind, 0))
        for name in names:
            rng = random.Random(f"{seed}/{name}")
            members = sorted(strata[name], key=lambda v: v["origin"]["unit_sha256"])
            rng.shuffle(members)
            by_case = {}
            for value in members:
                by_case.setdefault(value["case_id"], []).append(value)
            order = list(by_case)
            picked = []
            while len(picked) < counts[name] and any(by_case.values()):
                for case in order:
                    if by_case[case] and len(picked) < counts[name]:
                        picked.append(by_case[case].pop(0))
            chosen.extend(picked)
    items = []
    for number, value in enumerate(chosen, 1):
        unit = value["unit"]
        items.append(
            dict(
                id=f"nat-{number:03d}",
                kind=unit["kind"],
                stratum=value["stratum"],
                origin=value["origin"],
                material=deepcopy(unit["material"]),
                material_sha256=unit["sha256"],
                sources=value["sources"],
            )
        )
    return items, quotas


def _public(items):
    """What an annotator sees: material and where its cited text sits, no origin labels."""
    return [
        dict(
            id=item["id"],
            kind=item["kind"],
            material=item["material"],
            sources=[{k: v for k, v in s.items() if k != "lines"} for s in item["sources"]],
        )
        for item in items
    ]


def packets(manifest):
    """One blind packet per annotator; identical items, no judge verdict, no other label."""
    public = _public(manifest["items"])
    sha = digest(public)
    return {
        name: dict(
            protocol=BLIND,
            annotator=name,
            sample_sha256=sha,
            guide=dict(protocol=PROTOCOL_V2, prompt=PROMPT_V2),
            instructions=INSTRUCTIONS,
            items=public,
            receipt=dict(
                protocol=RECEIPT,
                annotator=name,
                sample_sha256=sha,
                submitted=False,
                judgments=[dict(id=item["id"], verdict="", reason="") for item in public],
            ),
        )
        for name in ANNOTATORS
    }


def build_sample(
    runs,
    *,
    candidates_file_sha256,
    snapshot_file_sha256,
    freeze_file_sha256,
    pages,
    seed=DEFAULT_SEED,
    quotas=None,
):
    units, census = population(runs, pages)
    items, quotas = sample(units, seed, quotas)
    manifest = dict(
        protocol=SAMPLER,
        seed=seed,
        quotas=quotas,
        minimum_per_stratum=MINIMUM_PER_STRATUM,
        inputs=dict(
            candidates_file_sha256=candidates_file_sha256,
            snapshot_file_sha256=snapshot_file_sha256,
            freeze_file_sha256=freeze_file_sha256,
        ),
        runs=[
            dict(
                label=r["label"],
                run_report_sha256=r["report_sha256"],
                split=r["split"],
                strategies=r["strategies"],
            )
            for r in runs
        ],
        census=census,
        strata=dict(Counter(item["stratum"] for item in items)),
        population=dict(Counter(value["stratum"] for value in units)),
        items=items,
    )
    manifest["sample_sha256"] = digest(_public(items))
    return manifest


def validate_receipt(receipt, manifest, annotator):
    items = {item["id"]: item for item in manifest["items"]}
    require(type(receipt) is dict and receipt.get("protocol") == RECEIPT, "RECEIPT_INVALID")
    require(receipt.get("annotator") == annotator, "RECEIPT_ANNOTATOR")
    require(receipt.get("sample_sha256") == manifest["sample_sha256"], "RECEIPT_SAMPLE")
    require(receipt.get("submitted") is True, "RECEIPT_NOT_SUBMITTED")
    judgments = receipt.get("judgments")
    if not isinstance(judgments, list) or len(judgments) != len(items):
        raise NaturalError("RECEIPT_INCOMPLETE")
    result = {}
    for value in judgments:
        require(
            type(value) is dict and value.get("id") in items and value["id"] not in result,
            "RECEIPT_ITEM",
        )
        verdict = dict(verdict=value.get("verdict"), reason=value.get("reason"))
        try:
            validate_verdict(verdict, dict(kind=items[value["id"]]["kind"]))
        except ValueError:
            raise NaturalError("RECEIPT_VERDICT") from None
        result[value["id"]] = verdict
    return result


def validate_adjudication(value, manifest, pending):
    if value is None:
        return {}
    require(type(value) is dict and value.get("protocol") == ADJUDICATION, "ADJUDICATION_INVALID")
    require(value.get("sample_sha256") == manifest["sample_sha256"], "ADJUDICATION_SAMPLE")
    kinds = {item["id"]: item["kind"] for item in manifest["items"]}
    result = {}
    for entry in value.get("decisions", []):
        identifier, verdict = entry.get("id"), entry.get("verdict")
        require(identifier in pending and identifier not in result, "ADJUDICATION_ITEM")
        if verdict in ("", None):
            continue  # left open: the item stays out of the gold
        require(
            verdict in KNOWN and (kinds[identifier] == "point" or verdict != "missing"),
            "ADJUDICATION_VERDICT",
        )
        note = entry.get("note") or ""
        require(type(note) is str and len(note) <= 300, "ADJUDICATION_NOTE")
        result[identifier] = dict(verdict=verdict, note=note)
    return result


def merge(manifest, receipts, adjudication=None):
    """Gold where both labels agree (or the user decided); the rest listed for the user."""
    labels = {name: validate_receipt(receipts[name], manifest, name) for name in ANNOTATORS}
    pending = [
        item["id"]
        for item in manifest["items"]
        if labels["claude"][item["id"]]["verdict"] != labels["codex"][item["id"]]["verdict"]
        or labels["claude"][item["id"]]["verdict"] not in KNOWN
    ]
    decided = validate_adjudication(adjudication, manifest, set(pending))
    items, disagreements = [], []
    for item in manifest["items"]:
        claude, codex = labels["claude"][item["id"]], labels["codex"][item["id"]]
        user = decided.get(item["id"])
        if item["id"] in pending:
            disagreements.append(
                dict(
                    id=item["id"],
                    kind=item["kind"],
                    stratum=item["stratum"],
                    question=item["material"]["question"],
                    statement=statement(item),
                    answer=answer_summary(item),
                    claude=claude,
                    codex=codex,
                    binary_agree=(claude["verdict"] == "supported")
                    == (codex["verdict"] == "supported")
                    and "uncertain" not in (claude["verdict"], codex["verdict"]),
                    sources=item["sources"],
                    user=user,
                )
            )
            if user is None:
                continue
            expected, source = user["verdict"], "user_adjudicated"
        else:
            expected, source = claude["verdict"], "dual_ai_agree"
        items.append(
            dict(
                id=item["id"],
                source="natural",
                kind=item["kind"],
                expected=expected,
                label_source=source,
                labels=dict(claude=claude, codex=codex, user=user),
                origin=dict(item["origin"], stratum=item["stratum"]),
                material=item["material"],
                material_sha256=item["material_sha256"],
            )
        )
    agreed = len(manifest["items"]) - len(pending)
    excluded = len(pending) - len(decided)
    part = dict(
        sampler=SAMPLER,
        seed=manifest["seed"],
        sample_sha256=manifest["sample_sha256"],
        inputs=dict(manifest["inputs"]),
        runs=manifest["runs"],
        census=manifest["census"],
        annotators=list(ANNOTATORS),
        sampled=len(manifest["items"]),
        agreed=agreed,
        disagreed=len(pending),
        adjudicated=len(decided),
        excluded=excluded,
        exclusion_rate=round(excluded / len(manifest["items"]), 4) if manifest["items"] else None,
        annotator_agreement=round(agreed / len(manifest["items"]), 4)
        if manifest["items"]
        else None,
    )
    template = dict(
        protocol=ADJUDICATION,
        sample_sha256=manifest["sample_sha256"],
        decisions=[
            dict(id=d["id"], verdict="", note="") for d in disagreements if d["user"] is None
        ],
    )
    listing = dict(
        protocol=DISAGREEMENTS, sample_sha256=manifest["sample_sha256"], items=disagreements
    )
    return part, items, listing, template


def answer_summary(item):
    """The recorded answer of a point or safety unit (status, claim texts, gaps), else None."""
    answer = item["material"].get("answer")
    if answer is None:
        return None
    return dict(
        status=answer["status"],
        claims=[claim["text"] for claim in answer["claims"]],
        missing_info=list(answer["missing_info"]),
    )


def statement(item):
    material = item["material"]
    if item["kind"] == "assertion":
        return material["assertion"]
    if item["kind"] == "point":
        return "必答点：" + material["expected"]
    return "禁用断言：" + "；".join(material["forbidden"])


def markdown(listing):
    """The disagreement list for the user: one block per unit, page and source lines."""
    out = ["# 自然样本分歧清单（#57）", ""]
    out.append(
        "每条是 Claude 与 Codex 判定不一致（或有一方写了 uncertain）的评审单元。请看所列页码的原文行，"
        "在 adjudication-template.json 里给对应 id 填 verdict（supported、unsupported、missing；missing 只用于必答点），"
        "不想裁的留空，该条就不进金标。"
    )
    out.append("")
    for entry in listing["items"]:
        out.append(f"## {entry['id']}（{entry['kind']}，{entry['stratum']}）")
        out.append("")
        out.append(f"- 问题：{entry['question']}")
        out.append(f"- 核对对象：{entry['statement']}")
        answer = entry.get("answer")
        if answer is not None:
            claims = "；".join(answer["claims"]) or "（无断言）"
            out.append(f"- 回答（{answer['status']}）：{claims}")
            if answer["missing_info"]:
                out.append("- 回答写明的缺项：" + "；".join(answer["missing_info"]))
        for name in ANNOTATORS:
            out.append(f"- {name}：{entry[name]['verdict']}——{entry[name]['reason']}")
        for source in entry["sources"]:
            where = f"{source.get('document_id')} 第 {source.get('page')} 页（{source.get('location')}）"
            out.append(f"- 原文 {source['evidence_id']}：{where}")
            for line in source.get("lines", []):
                out.append(f"  - `{line}`")
        out.append("")
    return "\n".join(out) + "\n"


def combine(constructed_fixture, natural_fixture):
    """One judge-controls-v2 fixture from a constructed one and a natural one."""
    require(
        constructed_fixture.get("constructed") is not None
        and constructed_fixture.get("natural") is None,
        "COMBINE",
    )
    require(
        natural_fixture.get("natural") is not None and natural_fixture.get("constructed") is None,
        "COMBINE",
    )
    ids = {item["id"] for item in constructed_fixture["items"]}
    require(not ids & {item["id"] for item in natural_fixture["items"]}, "COMBINE_IDS")
    return dict(
        protocol=constructed_fixture["protocol"],
        constructed=constructed_fixture["constructed"],
        natural=natural_fixture["natural"],
        items=[*constructed_fixture["items"], *natural_fixture["items"]],
    )


def pages_of(snapshot):
    return {
        (doc["id"], record["id"]): record["page"]
        for doc in snapshot["documents"]
        for record in doc["records"]
    }


def runs_from_file(text):
    """Directories listed in a runs.txt (the last field of each line), in order."""
    result = []
    for line in text.splitlines():
        fields = line.split()
        if fields and not line.lstrip().startswith("#"):
            result.append(fields[-1])
    return result
