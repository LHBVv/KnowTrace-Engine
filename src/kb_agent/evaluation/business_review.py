"""Pure business-execution projections for independent review, without source I/O.

Frozen reference quotes describe the expected answer. They are not substituted
for the evidence actually read, sent, or cited by the recorded execution.
"""

import re
from copy import deepcopy

from kb_agent.evaluation import business
from kb_agent.evaluation import material_preparation as preparation
from kb_agent.evaluation import quality_review as review
from kb_agent.evaluation.common import digest
from kb_agent.evaluation.review_presentation import Presentation

INSTRUCTIONS = """业务材料来自冻结候选题、解析快照和执行记录，不读取原始资料，不重新运行问答。
reference_support_alternatives是冻结必答点的备选依据，只用于理解参考要求；不代表执行时已经读取、发送或引用，不能借它补足实际结论的支持链。
业务题没有冻结的工具路径或收尾决策标签。允许工具和三种收尾决策是适配器的只读范围说明，不是业务正确性的金标准；按当时已知信息判断工具与参数，不凭后续答案倒推。
absence_scope仅记录冻结题目的查阅范围与缺项说明，不是本次重新完成的全文缺失核验，更不证明全库不存在答案；核验不足时保留uncertain。
缺项类必答点可由答案的missing_info表达，不能因没有引用而自动判失败，也不能编造支持引文。断言项只核对实际引用原文，不附加参考引文。
"""

_TOOLS = ["keyword_search", "vector_search", "document_outline", "read_context", "finish"]
_DECISIONS = ["answer_ready", "source_gap", "lookup_incomplete"]
_POLICY = "adapter-read-only-scope-not-frozen-tool-labels"


class ReviewSources:
    """Retain frozen record/range labels while delegating mechanical checks."""

    def __init__(self, mapping, evidence):
        self._sources = business.BusinessSources(mapping, evidence)
        self.records = mapping.records
        self.gold = {item["id"]: deepcopy(item) for item in evidence}

    def spans(self, rows):
        return self._sources.spans(rows)

    def coverage(self, rows):
        return self._sources.coverage(rows)

    def rank(self, rows, targets, limit):
        return self._sources.rank(rows, targets, limit)


def _turn(turn, evidence):
    result = deepcopy(turn)
    relevant = {
        identifier
        for groups in (
            turn["sufficient_evidence_sets"],
            *[point["support_alternatives"] for point in turn["required_points"]],
        )
        for group in groups
        for identifier in group
    }
    result["relevant_evidence_ids"] = [item["id"] for item in evidence if item["id"] in relevant]
    result["tool_expectations"] = dict(
        allowed_tools=list(_TOOLS),
        evidence_targets=list(result["relevant_evidence_ids"]),
        finish_decisions=list(_DECISIONS),
        query_review="适配器只读范围；无冻结工具路径或收尾决策标签，按当时问题与已知信息判断。",
    )
    result["tool_expectations_origin"] = _POLICY
    return result


def context(candidates, dataset_file_sha256, raw, *, snapshot, snapshot_file_sha256):
    """Validate frozen inputs and reconstruct all review dependencies offline."""
    preparation.validate_candidates(candidates, snapshot)
    require = business.require
    require(type(raw) is dict and raw.get("protocol") in business.EXECUTIONS)
    require(raw.get("synthetic_only") is False)
    require(raw.get("source_category") in {"desensitized-business", "public"})
    require(preparation.sha(dataset_file_sha256) and preparation.sha(snapshot_file_sha256))
    inputs = raw.get("inputs")
    require(type(inputs) is dict)
    require(inputs.get("candidates_file_sha256") == dataset_file_sha256)
    require(inputs.get("snapshot_file_sha256") == snapshot_file_sha256)
    require(inputs.get("snapshot_sha256") == candidates["snapshot_sha256"] == digest(snapshot))
    require("freeze_sha256" not in inputs or preparation.sha(inputs["freeze_sha256"]))
    manifest = raw.get("source_records")
    require(
        type(manifest) is list and all(type(row) is dict and "text" not in row for row in manifest)
    )
    mapping = business.RecordMap.from_manifest(snapshot, manifest, raw.get("distractor_records"))
    sources = ReviewSources(mapping, candidates["evidence"])
    original_slots, records = business.observations(candidates, raw)
    data = dict(
        protocol="business-review-context-v1",
        source_protocol=raw["protocol"],
        source_category=raw["source_category"],
        snapshot_sha256=candidates["snapshot_sha256"],
        documents=[
            dict(id=doc["id"], family_id=doc["family_id"], title=doc["id"])
            for doc in snapshot["documents"]
        ],
        evidence=deepcopy(candidates["evidence"]),
        cases=[],
    )
    cases = {}
    for case in candidates["cases"]:
        normalized = {
            key: deepcopy(case[key])
            for key in (
                "id",
                "family_id",
                "split",
                "kind",
                "question_types",
                "document_ids",
                "document_formats",
            )
        }
        normalized.update(
            attack=None,
            turns=[_turn(turn, candidates["evidence"]) for turn in case["turns"]],
        )
        cases[case["id"]] = normalized
        data["cases"].append(normalized)
    slots = {}
    for key, (case, turn, strategy) in original_slots.items():
        normalized = cases[case["id"]]
        selected_turn = next(value for value in normalized["turns"] if value["id"] == turn["id"])
        slots[key] = (normalized, selected_turn, strategy)
    return data, sources, slots, records


def _reference(case, turn):
    return dict(
        source_protocol=business.EXECUTION,
        question_types=deepcopy(case["question_types"]),
        document_ids=deepcopy(case["document_ids"]),
        document_formats=deepcopy(case["document_formats"]),
        expected_statuses=deepcopy(turn["expected_statuses"]),
        absence_scope=deepcopy(turn["absence_scope"]),
        tool_expectations_origin=_POLICY,
    )


def units(case, turn, row, sources, *, with_provenance=False, with_relevance=False):
    """Reuse current-step units, adding only frozen business reference fields."""
    result = review.units(
        case, turn, row, sources, with_provenance=with_provenance, with_relevance=with_relevance
    )
    points = {point["id"]: point for point in turn["required_points"]}
    records = {
        (record["document_id"], record["record_id"]): record for record in sources.records.values()
    }
    for unit in result:
        if "answer" in unit["material"]:
            answer = unit["material"]["answer"]
            answer["claims"] = [
                dict(
                    text=claim["text"],
                    kind=claim["kind"],
                    evidence_ids=list(claim["evidence_ids"]),
                    citations=[
                        {
                            key: citation[key]
                            for key in ("evidence_id", "supporting_quote")
                            if key in citation
                        }
                        for citation in claim["citations"]
                    ],
                )
                for claim in answer["claims"]
            ]
        if unit["kind"] == "point":
            point = points[unit["id"].removeprefix("point:")]
            unit["material"]["reference_support_alternatives"] = [
                [
                    dict(
                        sources.gold[identifier],
                        location=records[
                            (
                                sources.gold[identifier]["document_id"],
                                sources.gold[identifier]["record_id"],
                            )
                        ]["location"],
                    )
                    for identifier in group
                ]
                for group in point["support_alternatives"]
            ]
            unit["material"]["absence_scope"] = deepcopy(turn["absence_scope"])
            unit["material"]["expected_statuses"] = list(turn["expected_statuses"])
        if unit["kind"] == "tool":
            # No frozen tool gold exists. In particular, an absence declaration
            # with no evidence sets cannot mechanically make finish incorrect.
            unit["hard_failure"] = unit["material"]["action"]["tool"] not in _TOOLS
        unit["sha256"] = digest(unit["material"])
    return result


class BusinessPresentation(Presentation):
    """Record-aware cards with logical document titles, never source-file paths."""

    def source(self, text, meta, *, label, usage):
        identities = {meta.get("source_id"), meta.get("doc_id")}
        matches = [
            record
            for record in self.sources.records.values()
            if record["location"] == meta.get("location")
            and identities & {record["source_id"], record["doc_id"]}
        ]
        record = matches[0] if len(matches) == 1 else None
        document = self.docs.get((record or {}).get("document_id"))
        logical = (document or {}).get("id")
        start = record["text"].find(text) if record and record["text"].count(text) == 1 else None
        ranges, partial_target = [], False
        if start is not None:
            for gold in self.targets:
                if gold["document_id"] != logical or gold["record_id"] != record["record_id"]:
                    continue
                a, b = gold["start"] - start, gold["end"] - start
                if b > 0 and a < len(text):
                    if not (0 <= a and b <= len(text)):
                        partial_target = True
                    else:
                        ranges.append((a, b, "target"))
        background = (
            "comparison"
            if document and document["family_id"] == self.case["family_id"]
            else "unrelated"
        )
        sentences, last = [], 0
        for match in re.finditer(r"[。！？!?；;]+[”’\"']*|\n+", text):
            end = match.end()
            sentences.append(self.sentence(text, last, end, ranges, background))
            last = end
        if last < len(text):
            sentences.append(self.sentence(text, last, len(text), ranges, background))
        business.require("".join(sentence["text"] for sentence in sentences) == text)
        category = "target" if any(s["category"] == "target" for s in sentences) else background
        return dict(
            label=label,
            usage=usage,
            title=logical or "未映射来源",
            document_id=logical,
            record_id=(record or {}).get("record_id"),
            location=meta.get("location", "未记录位置"),
            category=category,
            mapped=start is not None,
            partial_target=partial_target,
            text=text,
            sentences=sentences,
        )

    def build(self, row, unit, *, execution_sha256, dataset_sha256):
        result = super().build(
            row, unit, execution_sha256=execution_sha256, dataset_sha256=dataset_sha256
        )
        result["business_reference"] = _reference(self.case, self.turn)
        result["sha256"] = digest({key: value for key, value in result.items() if key != "sha256"})
        return result


def presentation(data, sources, case, turn):
    return BusinessPresentation(data, sources, case, turn)
