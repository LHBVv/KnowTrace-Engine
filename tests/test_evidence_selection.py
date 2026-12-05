import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kb_agent.grounding.evidence_selection import (
    QAError,
    position_cards,
    resolve_selection,
    retain_topic_documents,
    selection_payload,
)


class SelectionTests(unittest.TestCase):
    def test_model_can_select_but_cannot_replace_evidence(self):
        rows = [dict(source_id="fixture", source="自编", location="1", text="原文正文")]
        cards, lookup = position_cards(rows)

        def response(value, finish="stop"):
            return {
                "choices": [{"finish_reason": finish, "message": {"content": json.dumps(value)}}]
            }

        for value in [{"selected_ids": ["P1.S1"], "text": "伪造"}, {"selected_ids": ["P2.S1"]}]:
            with self.assertRaises(QAError):
                resolve_selection(response(value), cards, lookup, 2)
        with self.assertRaises(QAError):
            resolve_selection(response({"selected_ids": ["P1.S1"]}, "length"), cards, lookup, 2)
        ids, values = resolve_selection(response({"selected_ids": ["P1.S1"]}), cards, lookup, 2)
        self.assertEqual(values[0]["text"], rows[0]["text"])
        values[0]["text"] = "调用方修改"
        self.assertEqual(lookup["P1.S1"]["text"], rows[0]["text"])

    def test_repeated_selection_does_not_invent_additional_evidence(self):
        cards, lookup = position_cards(
            [dict(source_id="a", source="自编", location="1", text="原文")]
        )
        content = '{"selected_ids": ["P1.S1", "P1.S1"]}'
        raw = {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}
        ids, hits = resolve_selection(raw, cards, lookup, 2)
        self.assertEqual(ids, ["P1.S1"])
        self.assertEqual(len(hits), 1)
        self.assertEqual(raw["choices"][0]["message"]["content"], content)

    def test_empty_selection_is_allowed_without_fabricating_evidence(self):
        cards, lookup = position_cards(
            [dict(source_id="fixture", source="自编", location="1", text="无关正文")]
        )
        payload = selection_payload("虚构问题", cards, "local-test")
        self.assertEqual(
            payload["response_format"]["json_schema"]["schema"]["properties"]["selected_ids"][
                "items"
            ]["enum"],
            ["P1.S1"],
        )
        response = {
            "choices": [{"finish_reason": "stop", "message": {"content": '{"selected_ids": []}'}}]
        }
        self.assertEqual(resolve_selection(response, cards, lookup, 4), ([], []))

    def test_long_positions_are_complete_and_contiguous(self):
        body = (
            "自编起点。"
            + "重复说明。" * 160
            + "中部关键条件：只有人工确认身份后才可补标。"
            + "结尾说明。" * 120
        )
        cards, lookup = position_cards(
            [dict(source_id="fixture", source="自编", location="1", text=body)]
        )
        self.assertGreater(len(cards), 1)
        self.assertEqual("".join(c["text"] for c in cards), body)
        for c in cards:
            hit = lookup[c["id"]]
            meta = hit["metadata"]
            self.assertEqual(hit["text"], body[meta["position_start"] : meta["position_end"]])
        short = body[700:1070]
        c, _ = position_cards([dict(source_id="fixture", source="自编", location="1", text=short)])
        self.assertEqual(c[0]["text"], short)

    def test_direct_topic_document_survives_sparse_navigation(self):
        rows = [
            dict(source_id="a", source="标签故障方案", location="1", text="自编封面"),
            dict(source_id="a", source="标签故障方案", location="2", text="完整方案"),
            dict(source_id="b", source="周会议题", location="1", text="只列出问题"),
        ]
        self.assertEqual(retain_topic_documents(rows, "标签故障问题有哪些方案", ["b"]), ["a", "b"])
        with self.assertRaises(QAError):
            retain_topic_documents(rows, "标签故障是什么", ["unknown"])


if __name__ == "__main__":
    unittest.main()
