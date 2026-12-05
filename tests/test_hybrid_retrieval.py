"""完全自编记录；不把模拟排名当作真实模型质量结果。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kb_agent.retrieval.hybrid_retrieval import (
    CorpusSearch,
    deduplicate_evidence,
    glossary_evidence,
    retrieve_hybrid,
)


def row(source, location, text, title="虚构手册"):
    return dict(source_id=source, location=location, text=text, source=title)


class HybridTests(unittest.TestCase):
    def test_glossary_preserves_distant_document_context_under_renaming(self):
        for acronym in ("RFD", "XYZ"):
            rows = [row("a", "1", f"{acronym}\tRequest Fulfillment\t请求到兑现")]
            rows += [row("a", str(i), "自编中间说明") for i in range(2, 8)]
            rows += [row("a", "8", "跨部门等待减少，结果由流程责任人负责。")]
            rows += [row("b", "1", f"质检中心支持{acronym}；质检中心的核心价值是统一抽检记录。")]
            result = CorpusSearch(list(reversed(rows))).candidates(f"{acronym}的核心价值是什么", 1)
            self.assertTrue(
                any(r["location"] == "8" and r["source_id"] == "a" for r in result["records"])
            )
            self.assertEqual(result["aliases"][0]["alias"], "请求到兑现")
            self.assertEqual(result["documents"][0]["mode"], "complete_document")

    def test_ambiguous_glossary_is_not_silently_collapsed(self):
        rows = [
            row("a", "1", "RFD\tRequest Fulfillment\t请求到兑现"),
            row("b", "1", "RFD\tReady For Dispatch\t待发运指标"),
        ]
        result = CorpusSearch(rows).candidates("RFD是什么")
        self.assertTrue(result["ambiguous_alias"])
        self.assertEqual(len(result["aliases"]), 2)

    def test_generation_glossary_is_exact_source_text_and_keeps_ambiguity(self):
        records = [
            row("a", "1", "前言\nRFD\tRequest Fulfillment\t 请求到兑现 \n结尾"),
            row("b", "1", "RFD\tReady For Dispatch\t待发运指标"),
        ]
        hits = glossary_evidence(records, "RFD是什么")
        self.assertEqual(len(hits), 2)
        for hit, record in zip(hits, records, strict=True):
            meta = hit["metadata"]
            self.assertEqual(
                hit["text"], record["text"][meta["position_start"] : meta["position_end"]]
            )
        self.assertEqual(glossary_evidence(records, "XYZ是什么"), [])

    def test_topic_title_can_select_complete_options_document(self):
        rows = [
            row("a", "1", "虚构封面", "标签异常方案"),
            row("a", "8", "重扫适用于标签完整但扫描失败。", "标签异常方案"),
            row("a", "9", "补标适用于标签破损且身份已人工确认。", "标签异常方案"),
            row("b", "1", "本月核心工作价值分析。", "虚构例会"),
        ]
        result = CorpusSearch(rows).candidates("标签异常问题有哪些解决方案，分别适用于什么情况", 1)
        self.assertEqual({r["location"] for r in result["records"]}, {"1", "8", "9"})

    def test_equivalent_text_keeps_provenance_but_not_negation_or_numeric_changes(self):
        texts = [
            "虚构规则：允许退回10件",
            "虚构规则：允许\n退回10件",
            "虚构规则：不允许退回10件",
            "虚构规则：允许退回11件",
        ]
        hits = [
            dict(text=t, metadata={"source_id": str(i), "location": "1", "chunk": 1})
            for i, t in enumerate(texts)
        ]
        result = deduplicate_evidence(hits)
        self.assertEqual(len(result), 3)
        self.assertEqual(len(result[0]["equivalent_sources"]), 2)
        self.assertNotIn("equivalent_sources", hits[0])

    def test_duplicate_positions_and_mismatched_context_rejected(self):
        a = row("a", "1", "正文")
        with self.assertRaises(ValueError):
            CorpusSearch([a, a])
        with self.assertRaises(ValueError):
            CorpusSearch([dict(a, context_prefix="不匹配")])

    def test_hybrid_rejects_untrusted_dense_hit(self):
        r = row("a", "1", "虚构补标规则")

        class BadIndex:
            chunks = [
                dict(
                    id="a", text=r["text"], metadata={"source_id": "a", "location": "1", "chunk": 1}
                )
            ]

            def search(self, q, k):
                return [dict(text="伪造", metadata=self.chunks[0]["metadata"])]

        with self.assertRaises(ValueError):
            retrieve_hybrid(BadIndex(), [r], "补标规则")


if __name__ == "__main__":
    unittest.main()
