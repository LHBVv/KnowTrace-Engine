"""公共证据与连续引文协议回归；只用固定自编材料。"""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kb_agent.grounding import qa_common as qa


def evidence():
    record = qa.sample_records()[0]
    return qa.validate_evidence([{"source_id": record["source_id"], "text": record["text"]}])


def response(answer, finish="stop"):
    return {
        "choices": [{"finish_reason": finish, "message": {"content": json.dumps(answer)}}],
        "usage": {"total_tokens": 100, "unexpected": "do not display"},
    }


def supported():
    return {
        "status": "supported",
        "claims": [
            {
                "text": "应记录承诺交期。",
                "evidence_id": "E1",
                "supporting_quote": "交付延期分析应记录承诺交期",
            }
        ],
        "missing_info": [],
    }


class QACommonTests(unittest.TestCase):
    def test_modified_or_unknown_evidence_is_rejected(self):
        for bad in (
            [{"source_id": "sample-0", "text": "PRIVATE-CONTENT"}],
            [{"source_id": "client-1", "text": "PRIVATE-CONTENT"}],
            [{"source_id": "sample-0", "text": "", "path": "/private/file"}],
            [],
        ):
            with self.subTest(bad=bad), self.assertRaises(qa.QAError):
                qa.validate_evidence(bad)

    def test_invalid_citation_and_uncited_claim_are_rejected(self):
        for source_id in ("E99", "", None, ["E1"]):
            answer = supported()
            answer["claims"][0]["evidence_id"] = source_id
            with self.assertRaises(qa.QAError):
                qa.validate_answer(response(answer), evidence())

    def test_missing_empty_or_fabricated_quote_is_rejected(self):
        for quote in (
            "",
            "  ",
            None,
            ["承诺交期"],
            "取消订单不计入分母或分子",
            "承诺交期……延期原因",
        ):
            answer = supported()
            answer["claims"][0]["supporting_quote"] = quote
            with self.subTest(quote=quote), self.assertRaises(qa.QAError):
                qa.validate_answer(response(answer), evidence())
        answer = supported()
        del answer["claims"][0]["supporting_quote"]
        with self.assertRaises(qa.QAError):
            qa.validate_answer(response(answer), evidence())

    def test_quote_must_belong_to_its_cited_source(self):
        records = qa.sample_records()[:2]
        sources = qa.validate_evidence(
            [{"source_id": r["source_id"], "text": r["text"]} for r in records]
        )
        answer = supported()
        answer["claims"][0]["evidence_id"] = "E2"
        with self.assertRaises(qa.QAError):
            qa.validate_answer(response(answer), sources)

    def test_quote_check_does_not_establish_semantic_support(self):
        # 回归记录真实坏例：下面的计算规则并不受原文支持。
        # 子串检查仍会通过，必须人工判为失败，不能把此校验器当语义裁判。
        record = qa.sample_records()[3]
        sources = qa.validate_evidence([{"source_id": record["source_id"], "text": record["text"]}])
        answer = {
            "status": "supported",
            "claims": [
                {
                    "text": "取消订单应单独说明，不计入准时交付率的分母或分子。",
                    "evidence_id": "E1",
                    "supporting_quote": "取消订单单独说明",
                }
            ],
            "missing_info": [],
        }
        checked, _ = qa.validate_answer(response(answer), sources)
        self.assertEqual(checked, answer)

    def test_insufficient_evidence_and_usage_allowlist(self):
        answer = {"status": "insufficient", "claims": [], "missing_info": ["没有提供营业收入。"]}
        checked, usage = qa.validate_answer(response(answer), evidence())
        self.assertEqual(checked["status"], "insufficient")
        self.assertEqual(usage, {"total_tokens": 100})
        answer["claims"] = supported()["claims"]
        with self.assertRaises(qa.QAError):
            qa.validate_answer(response(answer), evidence())

    def test_empty_malformed_and_truncated_response_fail(self):
        cases = [
            {},
            {"choices": []},
            response(supported(), "length"),
            {"choices": [{"finish_reason": "stop", "message": {"content": "not JSON"}}]},
        ]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(qa.QAError):
                qa.validate_answer(case, evidence())


if __name__ == "__main__":
    unittest.main()
