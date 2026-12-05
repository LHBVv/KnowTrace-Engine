import hashlib
import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kb_agent.grounding.grounded_answer import (
    QAError,
    build_payload,
    claim_evidence_limit,
    make_catalog,
)
from kb_agent.grounding.grounded_answer import resolve_answer as resolve_with_payload


def response(ids, text="自编可核对结论", finish="stop"):
    return {
        "choices": [
            {
                "finish_reason": finish,
                "message": {
                    "content": json.dumps(
                        {
                            "status": "supported",
                            "claims": [{"text": text, "kind": "fact", "evidence_ids": ids}],
                            "missing_info": [],
                        }
                    )
                },
            }
        ]
    }


def resolve_answer(response, catalog):
    return resolve_with_payload(response, catalog, build_payload("虚构问题", catalog, "local-test"))


class GroundedAnswerTests(unittest.TestCase):
    def catalog(self):
        return make_catalog(
            [
                {
                    "text": "自编说明：甲\n乙\t丙。" * 30,
                    "metadata": {"source_id": "fixture", "location": "第1段", "source": "虚构说明"},
                }
            ],
            80,
        )

    def test_contiguous_offsets_preserve_whitespace_and_original(self):
        text = "自编说明：甲\n乙\t丙。" * 30
        c = self.catalog()
        self.assertEqual("".join(x["text"] for x in c), text)
        for x in c:
            self.assertEqual(x["text"], text[x["start"] : x["end"]])
        raw = response([c[0]["id"]])
        before = deepcopy(raw)
        answer = resolve_answer(raw, c)
        self.assertEqual(raw, before)
        self.assertEqual(answer["claims"][0]["citations"][0]["supporting_quote"], c[0]["text"])

    def test_dropped_unknown_and_duplicate_ids_are_rejected(self):
        c = self.catalog()
        for ids in [["E99"], [c[-1]["id"]], [c[0]["id"], c[0]["id"]]]:
            with self.assertRaises(QAError):
                resolve_answer(response(ids), c[:1])
        with self.assertRaises(QAError):
            resolve_answer(response([c[0]["id"]]), [c[0], c[0]])

    def test_conclusions_under_insufficient_are_dropped_and_the_gaps_kept(self):
        # #49: a correct "not disclosed" answer is no longer rejected for its extra claims.
        c = self.catalog()

        def answer(claims, missing):
            body = dict(status="insufficient", claims=claims, missing_info=missing)
            return {
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(body)}}]
            }

        claim = {"text": "现有证据只披露半年数据", "kind": "fact", "evidence_ids": [c[0]["id"]]}
        result = resolve_answer(answer([claim, claim], ["资料未披露全年营业收入"]), c)
        self.assertEqual(result["status"], "insufficient")
        self.assertEqual(result["claims"], [])
        self.assertEqual(result["missing_info"], ["资料未披露全年营业收入"])
        self.assertEqual(result["dropped_claims"], 2)
        self.assertNotIn("dropped_claims", resolve_answer(answer([], ["资料未披露"]), c))
        with self.assertRaises(QAError):  # no stated gap: still inconsistent
            resolve_answer(answer([claim], []), c)

    def test_truncated_valid_json_is_still_rejected(self):
        c = self.catalog()
        with self.assertRaises(QAError):
            resolve_answer(response([c[0]["id"]], finish="length"), c)

    def test_valid_reference_does_not_certify_semantics(self):
        c = self.catalog()
        answer = resolve_answer(response([c[0]["id"]], text="完全无依据的销售额是三亿元"), c)
        self.assertEqual(answer["reference_check"], "passed")
        self.assertEqual(answer["semantic_review"], "pending")

    def test_schema_contains_only_sent_ids_and_does_not_request_quotes(self):
        c = self.catalog()[:1]
        payload = build_payload("虚构问题", c, "local-test")
        props = payload["response_format"]["json_schema"]["schema"]["properties"]["claims"][
            "items"
        ]["properties"]
        self.assertEqual(props["evidence_ids"]["items"]["enum"], [c[0]["id"]])
        self.assertNotIn("supporting_quote", props)

    def test_multi_source_synthesis_keeps_each_source(self):
        c = make_catalog(
            [
                {"text": "甲规则", "metadata": {"source_id": "a", "location": "1"}},
                {"text": "乙规则", "metadata": {"source_id": "b", "location": "2"}},
            ]
        )
        answer = resolve_answer(response([x["id"] for x in c]), c)
        self.assertEqual(len(answer["claims"][0]["citations"]), 2)

    def test_a_claim_cites_at_most_five_evidence_ids(self):
        # 11-01: a two-company comparison cited four and the whole answer was refused.
        c = make_catalog(
            [
                {"text": f"第{n}家规则", "metadata": {"source_id": f"s{n}", "location": "1"}}
                for n in range(6)
            ]
        )
        payload = build_payload("虚构问题", c, "local-test")
        props = payload["response_format"]["json_schema"]["schema"]["properties"]["claims"][
            "items"
        ]["properties"]
        self.assertEqual(props["evidence_ids"]["maxItems"], 5)
        answer = resolve_answer(response([x["id"] for x in c[:5]]), c)
        self.assertEqual(len(answer["claims"][0]["citations"]), 5)
        with self.assertRaises(QAError):
            resolve_answer(response([x["id"] for x in c]), c)

    def test_a_recorded_request_keeps_its_own_limit(self):
        # Runs before 11-01 were sent with a limit of 3: they rebuild byte for byte and keep it.
        c = make_catalog(
            [
                {"text": f"第{n}家规则", "metadata": {"source_id": f"s{n}", "location": "1"}}
                for n in range(4)
            ]
        )
        old = build_payload("虚构问题", c, "local-test", evidence_limit=3)
        self.assertEqual(
            hashlib.sha256(old["messages"][0]["content"].encode()).hexdigest(),
            "9a78e50a870c85e58daf7a48f18c6b8fcb2ca172ca0836d594dbfdc37834a96c",
        )
        self.assertEqual(claim_evidence_limit(old), 3)
        self.assertEqual(len(resolve_with_payload(response([c[0]["id"]]), c, old)["claims"]), 1)
        with self.assertRaises(QAError):
            resolve_with_payload(response([x["id"] for x in c]), c, old)
        with self.assertRaises(QAError):
            build_payload("虚构问题", c, "local-test", evidence_limit=4)

    def test_catalog_mutation_after_request_is_rejected(self):
        c = self.catalog()
        payload = build_payload("虚构问题", c, "local-test")
        c[0]["text"] = c[0]["text"].replace("甲", "丁")
        with self.assertRaises(QAError):
            resolve_with_payload(response([c[0]["id"]]), c, payload)

    def test_malformed_catalog_is_controlled_error(self):
        for c in ([None], {}, [{"id": "x", "text": "正文"}]):
            with self.assertRaises(QAError):
                build_payload("虚构问题", c, "local-test")


if __name__ == "__main__":
    unittest.main()


def test_the_pipeline_sends_the_configured_citation_limit(tmp_path):
    # The earlier limit-3 prompt stays selectable, for comparing the two in one session.
    from test_qa_api import FakeGateway, FakeWorker

    from kb_agent.config import LocalSettings
    from kb_agent.grounding.grounded_answer import system_prompt
    from kb_agent.qa.pipeline import QAPipeline
    from kb_agent.retrieval.models import model_fingerprint
    from kb_agent.storage.qa_runs import RunStore

    for limit in (3, 5):
        settings = LocalSettings(data_dir=tmp_path / str(limit), answer_evidence_limit=limit)
        worker, gateway = FakeWorker(), FakeGateway()
        worker.start()
        worker.result["retrieval"] = dict(
            index=model_fingerprint(settings, ""),
            candidate_count=7,
            selected_count=1,
            retrieval_ms=1.0,
            rerank_ms=2.0,
            rerank_enabled=True,
        )
        qa = QAPipeline(worker, gateway, RunStore(tmp_path / str(limit) / "runs"), settings)
        qa.answer("先做什么？")
        sent = gateway.calls[0]
        assert claim_evidence_limit(sent) == limit
        assert sent["messages"][0]["content"] == system_prompt(limit)
    assert LocalSettings(data_dir=tmp_path).answer_evidence_limit == 5
