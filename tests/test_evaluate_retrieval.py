"""验证评测口径、切块完整性与输出隔离；只用自编数据及模拟索引。"""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.evaluation.retrieval import (
    audit_chunks,
    coverage,
    make_probes,
    metrics,
    review_html,
    score_queries,
)


class Tokenizer:
    def encode(self, text, add_special_tokens=True, **kwargs):
        return list(text) + ([0, 0] if add_special_tokens else [])


def record(text="自编测试正文"):
    return dict(
        text=text,
        source_id="source-1",
        source="自编样本",
        source_path="synthetic.txt",
        location="第1段",
    )


def chunk(source, text, ordinal=1):
    return dict(
        id=str(ordinal),
        text=text,
        metadata=dict(
            {key: value for key, value in source.items() if key not in {"text", "context_prefix"}},
            chunk=ordinal,
        ),
    )


class EvaluationTests(unittest.TestCase):
    def test_coverage_accounts_for_overlap_whitespace_and_missing_tail(self):
        self.assertEqual(coverage("  alpha beta gamma\n", ["alpha beta", "beta gamma"]), (0, 3, 0))
        missing, _, unmapped = coverage("alpha beta gamma", ["alpha beta"])
        self.assertEqual((missing, unmapped), (5, 0))
        self.assertEqual(coverage("abc abc abc", ["abc abc", "abc abc"]), (0, 0, 0))
        self.assertEqual(coverage("aaaaa", ["aaa", "aaa", "aaa"]), (0, 0, 0))
        self.assertEqual(coverage("a" * 4000, ["a" * 500] * 9), (0, 0, 0))
        self.assertEqual(coverage("abcdef", ["xyz"]), (6, 0, 1))

    def test_audit_catches_missing_content_source_context_and_limit(self):
        source = record("表头\nabcdefghij")
        source["context_prefix"] = "表头\n"
        valid = [chunk(source, "表头\nabcdef", 1), chunk(source, "表头\ndefghij", 2)]
        self.assertTrue(audit_chunks([source], valid, Tokenizer(), 512)["structural_checks_passed"])
        bad = chunk(source, "abcdefghij")
        bad["metadata"]["source"] = "wrong source"
        stats = audit_chunks([source], [bad], Tokenizer(), 5)
        self.assertFalse(stats["structural_checks_passed"])
        self.assertEqual(stats["context_mismatches"], 1)
        self.assertEqual(stats["source_mismatches"], 1)
        self.assertEqual(stats["oversized_chunks"], 1)

    def test_position_scoring_does_not_accept_only_same_document(self):
        source = record()

        class FakeIndex:
            def search(self, query, top_k):
                return [
                    dict(text="wrong", metadata=dict(source, location="第2段"), distance=0.1),
                    dict(text=source["text"], metadata=source, distance=0.2),
                ]

        questions = [
            dict(id="q01", kind="scenario", query="自编提问", expected=[("source-1", "第1段")])
        ]
        public, _ = score_queries(FakeIndex(), questions, {"source-1": "docx-02"})
        self.assertEqual(public[0]["first_relevant_rank"], 2)
        self.assertEqual(metrics(public)["hit_at_1"], 0)
        self.assertEqual(metrics(public)["hit_at_3"], 1)

    def test_unanswerable_is_observation_not_failed_retrieval_or_abstention(self):
        rows = [
            dict(labelled=True, first_relevant_rank=2, elapsed_seconds=0.1),
            dict(labelled=False, first_relevant_rank=None, elapsed_seconds=0.2),
        ]
        result = metrics(rows)
        self.assertEqual(result["scored_questions"], 1)
        self.assertEqual(result["unanswerable_observations"], 1)
        self.assertEqual(result["hit_at_3"], 1)
        self.assertEqual(result["mrr_at_5"], 0.5)

    def test_report_excludes_private_text_and_html_escapes_it(self):
        marker = "<script>PRIVATE-SENTINEL</script>"
        source = record(marker)
        source.update(source=marker, source_path=marker, location=marker)

        class FakeIndex:
            def search(self, query, top_k):
                return [dict(text=marker, metadata=source, distance=0.1)]

        questions = [
            dict(
                id="docx-02-probe-01",
                kind="verbatim_probe",
                query=marker,
                expected=[("source-1", marker)],
                sample_id="docx-02",
            )
        ]
        public, private = score_queries(FakeIndex(), questions, {"source-1": "docx-02"})
        self.assertNotIn("PRIVATE-SENTINEL", json.dumps(public))
        view = review_html(private, [source], "自编审阅")
        self.assertNotIn("<script>", view)
        self.assertIn("&lt;script&gt;", view)
        self.assertIn("Content-Security-Policy", view)

    def test_probes_skip_table_context_and_keep_target_location(self):
        source = record("工作表：秘密表名\nA3=自编库存检查需要收集哪些信息与证据")
        source.update(context_prefix="工作表：秘密表名\n", worksheet="秘密表名")
        probes, _ = make_probes([source], [chunk(source, source["text"])], {"source-1": "xlsx-01"})
        self.assertEqual(len(probes), 1)
        self.assertNotIn("秘密表名", probes[0]["query"])
        self.assertNotIn("A3=", probes[0]["query"])
        self.assertEqual(probes[0]["expected"], [("source-1", "第1段")])

    def test_parser_generated_labels_are_not_probes(self):
        source = record("工作表：表\nA3=[公式缓存缺失；未计算]\nB3=12（数字格式 00000）")
        source.update(context_prefix="工作表：表\n", worksheet="表")
        probes, skipped = make_probes(
            [source], [chunk(source, source["text"])], {"source-1": "xlsx-01"}
        )
        self.assertEqual(probes, [])
        self.assertEqual(skipped, 1)

    def test_review_keeps_late_evidence_and_full_candidate(self):
        source = record("a" * 1500 + "LATE-EVIDENCE")
        question = dict(
            id="q01",
            query="LATE-EVIDENCE",
            expected=[("source-1", "第1段")],
            target_excerpt=source["text"],
        )
        private = [
            dict(
                question=question,
                score={"first_relevant_rank": 1},
                results=[dict(text=source["text"], metadata=source, distance=0.1)],
            )
        ]
        self.assertEqual(review_html(private, [source], "review").count("LATE-EVIDENCE"), 3)


if __name__ == "__main__":
    unittest.main()
