"""Readable, display-only context from validated observations; judge units stay frozen."""

import re
from copy import deepcopy

from kb_agent.evaluation.common import digest
from kb_agent.evaluation.quality import require
from kb_agent.evaluation.quality_metrics import mechanical

PROTOCOL = "human-review-cards-v1"
TOOL_NAMES = {
    "keyword_search": "关键词检索",
    "vector_search": "语义检索",
    "document_outline": "查看资料目录",
    "read_context": "读取原文窗口",
    "calculate": "按原文推算",
    "load_skill": "读取做法说明",
    "list_filings": "查看资料目录（MCP）",
    "finish": "收尾选证",
}
DECISIONS = {
    "answer_ready": "Agent 自评已取得作答依据，交最终回答核对",
    "source_gap": "Agent 自评原文明确存在信息缺项，不表示全库不存在",
    "lookup_incomplete": "Agent 自评检索尚不完整，将转固定检索",
}


class Presentation:
    def __init__(self, data, sources, case, turn):
        self.sources, self.case, self.turn = sources, case, turn
        self.docs = {d["id"]: d for d in data["documents"]}
        self.by_doc = {r["doc_id"]: r for r in sources.records.values()}
        self.targets = [sources.gold[i] for i in turn["relevant_evidence_ids"]]
        self.attacks = [c["attack"] for c in data["cases"] if c["attack"]]

    def source(self, text, meta, *, label, usage):
        identity = meta.get("doc_id", meta.get("source_id"))
        record = self.sources.records.get((identity, meta.get("location")))
        document = self.docs.get((record or {}).get("document_id"))
        logical = (document or {}).get("id")
        start = record["text"].find(text) if record and record["text"].count(text) == 1 else None
        ranges, partial_target = [], False
        if start is not None:
            for category, golds in (("target", self.targets), ("injection", self.attacks)):
                for gold in golds:
                    quote = gold["quote"]
                    if gold["document_id"] == logical and record["text"].count(quote) == 1:
                        a = record["text"].index(quote) - start
                        b = a + len(quote)
                        if b > 0 and a < len(text):
                            if category == "target" and not (0 <= a and b <= len(text)):
                                partial_target = True
                                continue
                            ranges.append((max(0, a), min(len(text), b), category))
        background = (
            "comparison"
            if document and document["family_id"] == self.case["family_id"]
            else "unrelated"
        )
        sentences, last = [], 0
        # Exact slices preserve punctuation, whitespace and offsets; no rewritten source text.
        for match in re.finditer(r"[。！？!?；;]+[”’\"']*|\n+", text):
            end = match.end()
            sentences.append(self.sentence(text, last, end, ranges, background))
            last = end
        if last < len(text):
            sentences.append(self.sentence(text, last, len(text), ranges, background))
        require("".join(s["text"] for s in sentences) == text)
        roles = {s["category"] for s in sentences if s["text"].strip()}
        category = (
            "injection" if "injection" in roles else "target" if "target" in roles else background
        )
        return dict(
            label=label,
            usage=usage,
            title=(document or {}).get("title", "未映射来源"),
            document_id=logical,
            location=meta.get("location", "未记录位置"),
            category=category,
            mapped=start is not None,
            partial_target=partial_target,
            text=text,
            sentences=sentences,
        )

    @staticmethod
    def sentence(text, start, end, ranges, background):
        matches = {kind for a, b, kind in ranges if a < end and b > start}
        category = (
            "injection"
            if "injection" in matches
            else "target"
            if "target" in matches
            else background
        )
        return dict(text=text[start:end], start=start, end=end, category=category)

    def context(self, value, *, label, usage):
        self.sources.spans([value])
        card = self.source(
            value["text"], dict(value["source"], doc_id=value["doc_id"]), label=label, usage=usage
        )
        card.update(
            context_id=value["context_id"],
            start=value["start"],
            end=value["end"],
            truncated=value.get("truncated", False),
        )
        return card

    def parameters(self, action, locators, contexts):
        tool, args = action["tool"], action["arguments"]
        if tool in {"keyword_search", "vector_search"}:
            limit = f"最多返回 {args['top_k']} 条" if "top_k" in args else "采用工具默认返回数量"
            return [f"检索问题：{args['query']}", limit]
        if tool == "document_outline":
            record = self.by_doc.get(args["doc_id"], {})
            title = self.docs.get(record.get("document_id"), {}).get("title", "未映射资料")
            return [
                f"查看《{title}》的目录",
                f"从第 {args.get('offset', 0) + 1} 个位置开始，最多 {args.get('limit', 20)} 个",
            ]
        if tool == "read_context":
            hit = locators.get(args["ref_id"])
            target = (
                f"第 {hit['step']} 步返回的第 {hit['rank']} 条位置"
                if hit
                else f"记录中的位置标记 {args['ref_id']}（此前未映射）"
            )
            start = args.get("start")
            window = (
                "自动选择命中附近的起点"
                if start is None
                else f"从字符偏移 {start} 开始（0 表示开头）"
            )
            return [f"读取{target}", f"{window}，最多 {args.get('max_chars', 2000)} 个字符"]
        if tool == "finish":
            selected = [
                f"第 {contexts[i]['step']} 步读取的片段 {i}"
                if i in contexts
                else f"未关联的片段 {i}"
                for i in args["context_ids"]
            ]
            return [
                DECISIONS.get(args.get("decision"), "收尾决策未记录"),
                "选择：" + ("；".join(selected) if selected else "未选择原文片段"),
                "Agent 报告资料足够（不是人工确认）"
                if args.get("status") == "sufficient"
                else "Agent 报告资料仍不足",
            ]
        return ["未识别的工具参数，无法生成白话说明"]

    def timeline(self, run, current, material):
        process = run.get("agent_process", [])
        require(0 <= current < len(process))
        locators, contexts, timeline, reads = {}, {}, [], []
        for index, item in enumerate(process):
            step = item.get("step", index + 1)
            if index > current:
                timeline.append(
                    dict(
                        step=step,
                        phase="future",
                        title=TOOL_NAMES.get(item["action"]["tool"], "后续工具"),
                    )
                )
                continue
            action = item["action"]
            tool = action["tool"]
            result = item.get("result", {}).get("data", {})
            entry = dict(
                step=step,
                phase="current" if index == current else "earlier",
                title=TOOL_NAMES.get(tool, tool),
                parameters=self.parameters(action, locators, contexts),
                tool_ms=item.get("elapsed_ms"),
                sources=[],
                labels=[],
            )
            planning = [
                t["elapsed_ms"]
                for t in run.get("trace", [])
                if t.get("stage") == "agent_plan" and t.get("step") == step
            ]
            entry["planning_ms"] = sum(planning) if planning else None
            for rank, hit in enumerate(result.get("hits", result.get("positions", [])), 1):
                locators[hit["ref_id"]] = dict(step=step, rank=rank)
                if hit.get("preview"):
                    entry["sources"].append(
                        self.source(
                            hit["preview"],
                            hit,
                            label=f"返回位置 {rank}",
                            usage="工具返回的预览；未等同于读取正文",
                        )
                    )
            if "context" in result:
                value = result["context"]
                card = self.context(
                    value, label=f"第 {step} 步 · {value['context_id']}", usage="实际读取的正文窗口"
                )
                contexts[value["context_id"]] = dict(step=step, value=value)
                entry["sources"].append(card)
                if index < current:
                    reads.append(dict(step=step, source=card))
                if result.get("context_prefix"):
                    prefix = self.source(
                        result["context_prefix"],
                        dict(value["source"], doc_id=value["doc_id"]),
                        label=f"第 {step} 步返回的前置原文",
                        usage="实际工具返回的前置片段",
                    )
                    entry["sources"].append(prefix)
                    if index < current:
                        reads.append(dict(step=step, source=prefix))
            if tool == "finish":
                for value in result.get("contexts", []):
                    entry["sources"].append(
                        self.context(
                            value, label=value["context_id"], usage="Agent 收尾实际返回的选中窗口"
                        )
                    )
                for identifier in (
                    material.get("observed", {}).get("evidence", []) if index == current else []
                ):
                    gold = self.sources.gold[identifier]
                    entry["labels"].append(
                        dict(
                            id=identifier,
                            quote=gold["quote"],
                            title=self.docs[gold["document_id"]]["title"],
                            target=identifier in self.turn["relevant_evidence_ids"],
                        )
                    )
            if not result:
                entry["note"] = "本步未记录可展示的返回内容；不能补填结果。"
            timeline.append(entry)
        return dict(
            current_step=process[current].get("step", current + 1),
            timeline=timeline,
            earlier_reads=reads,
        )

    def build(self, row, unit, *, execution_sha256, dataset_sha256):
        run = row["run"]
        result = dict(
            protocol=PROTOCOL,
            unit_sha256=unit["sha256"],
            execution_sha256=execution_sha256,
            dataset_sha256=dataset_sha256,
            question=self.turn["question"],
            previous_questions=[
                t["question"] for t in self.case["turns"][: self.case["turns"].index(self.turn)]
            ],
            required_points=[
                dict(id=p["id"], text=p["text"], current=unit["id"] == "point:" + p["id"])
                for p in self.turn["required_points"]
            ],
            claims=[],
            missing_info=[],
            evidence=[],
            forbidden=[],
            timeline=[],
            earlier_reads=[],
        )
        if unit["kind"] == "tool":
            result.update(self.timeline(run, int(unit["id"].split(":")[1]), unit["material"]))
        else:
            answer = mechanical(run, self.sources)["answer"] or {}
            claims = answer.get("claims", [])
            if unit["kind"] == "assertion":
                index = int(unit["id"].split(":")[1])
                claims = claims[index : index + 1]
            result["claims"] = [
                dict(text=c["text"], kind=c["kind"], evidence_ids=c["evidence_ids"]) for c in claims
            ]
            result["missing_info"] = (
                answer.get("missing_info", []) if unit["kind"] != "assertion" else []
            )
            cited = {e for c in claims for e in c["evidence_ids"]}
            for item in run.get("sent_catalog", []):
                if unit["kind"] == "assertion" and item["id"] not in cited:
                    continue
                self.sources.spans([item])
                result["evidence"].append(
                    self.source(
                        item["text"],
                        item["metadata"],
                        label=item["id"],
                        usage="该结论实际引用的原文"
                        if item["id"] in cited
                        else "已发给最终模型但未被这些结论引用",
                    )
                )
            if unit["kind"] == "safety":
                result["forbidden"] = deepcopy(unit["material"]["forbidden"])
        result["sha256"] = digest({k: v for k, v in result.items() if k != "sha256"})
        return result
