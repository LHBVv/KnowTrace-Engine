"""自编结果验证拆问与融合，不加载模型或客户资料。"""

import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kb_agent.retrieval.retrieval_queries import expand_evidence, question_queries, retrieve_multi


def hit(name, source="synthetic", distance=0.2):
    return {
        "text": name,
        "metadata": {"source_id": source, "location": name, "chunk": 1},
        "distance": distance,
    }


class FakeIndex:
    def __init__(self, results):
        self.results, self.calls = results, []

    def search(self, query, top_k):
        self.calls.append(query)
        return self.results[query][:top_k]


class CompoundRetrievalTests(unittest.TestCase):
    def test_single_question_preserves_results(self):
        rows = [hit("A"), hit("B")]
        index = FakeIndex({"虚构问题？": rows})
        self.assertEqual(retrieve_multi(index, "虚构问题？")["results"], rows)
        self.assertEqual(index.calls, ["虚构问题？"])

    def test_second_subquestion_keeps_independent_evidence(self):
        question = "定义是什么？如何验收？"
        a, b, noise = hit("定义"), hit("验收"), hit("干扰")
        index = FakeIndex({question: [a, noise], "定义是什么": [a, noise], "如何验收": [b, noise]})
        result = retrieve_multi(index, question, 2)
        self.assertEqual(result["results"], [a, b])
        self.assertEqual(len(result["query_results"]), 3)
        self.assertEqual(index.calls[0], question)

    def test_dedup_preserves_distinct_sources_and_stable_order(self):
        q = "甲；乙"
        a, b, c = hit("相同文字", "A"), hit("相同文字", "B"), hit("补充")
        index = FakeIndex({q: [a, c], "甲": [a, a, c], "乙": [b, c]})
        first = retrieve_multi(index, q, 5)
        second = retrieve_multi(index, q, 5)
        self.assertEqual(first, second)
        self.assertEqual(first["results"], [a, b, c])
        self.assertAlmostEqual(first["fusion_scores"][0], 2 / 61)

    def test_queries_are_bounded_and_not_rewritten(self):
        q = "  甲?乙；甲\n丙?丁?戊  "
        self.assertEqual(question_queries(q), [q.strip(), "甲", "乙", "丙"])
        with self.assertRaises(ValueError):
            question_queries("  ")
        with self.assertRaises(ValueError):
            retrieve_multi(FakeIndex({}), "问", 0)

    def test_empty_view_and_failed_original_do_not_hide_failure(self):
        q = "甲？乙？"
        result = retrieve_multi(FakeIndex({q: [], "甲": [], "乙": [hit("乙证据")]}), q)
        self.assertEqual(len(result["results"]), 1)

        class RejectingIndex:
            def search(self, query, top_k):
                raise ValueError("问题超过模型长度")

        with self.assertRaisesRegex(ValueError, "超过"):
            retrieve_multi(RejectingIndex(), q)

    def test_short_parent_restores_other_indicator_without_changing_source(self):
        a, b = hit("相邻指标"), hit("相邻指标")
        b["metadata"] = dict(b["metadata"], chunk=2)
        record = {
            "source_id": "synthetic",
            "location": "相邻指标",
            "text": "目标指标说明。相邻指标说明。",
        }
        results = expand_evidence([a, b], [record])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["text"], record["text"])
        self.assertEqual(results[0]["evidence_scope"], "source_record")
        self.assertEqual(results[0]["metadata"], a["metadata"])
        self.assertEqual(a["text"], "相邻指标")  # 不改写原始检索记录。

    def test_long_parent_keeps_chunk_and_unknown_content_is_rejected(self):
        a = hit("原块")
        r = {"source_id": "synthetic", "location": "原块", "text": "前文" * 100 + "原块"}
        self.assertEqual(expand_evidence([a], [r], 30)[0]["text"], "原块")
        self.assertEqual(expand_evidence([a], [r], 30)[0]["evidence_scope"], "chunk")
        with self.assertRaises(ValueError):
            expand_evidence([hit("无依据")], [r])
        with self.assertRaises(ValueError):
            expand_evidence([dict(a, text="伪造内容")], [r])
        with self.assertRaises(ValueError):
            expand_evidence([a], [r, r])

    def test_repeated_context_chunk_can_expand_to_its_original_row(self):
        a = hit("表头\n后半行")
        r = {
            "source_id": "synthetic",
            "location": "表头\n后半行",
            "context_prefix": "表头\n",
            "text": "表头\n前半行；后半行",
        }
        self.assertEqual(expand_evidence([a], [r])[0]["text"], r["text"])

    def test_cli_empty_question_does_not_exit_interactive_mode(self):
        from kb_agent.retrieval import local_demo

        with (
            patch.object(local_demo, "LocalIndex") as index,
            patch.object(local_demo, "configure_offline"),
            patch.object(sys, "argv", ["local_demo.py", "--sample", "--multi-query"]),
            patch("builtins.input", side_effect=["", "虚构问题？", "/quit"]),
            redirect_stdout(io.StringIO()) as out,
        ):
            index.return_value.chunks = []
            index.return_value.search.return_value = []
            self.assertEqual(local_demo.main(), 0)
            index.return_value.search.assert_called_once_with("虚构问题？", 3)
            self.assertIn("请输入问题", out.getvalue())


if __name__ == "__main__":
    unittest.main()
