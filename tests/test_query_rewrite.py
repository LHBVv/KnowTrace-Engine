"""K4: a colloquial question is rewritten for retrieval; the question itself stays."""

import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_qa_api import FakeGateway, FakeWorker
from test_query_split import CompanyIndex, RecordingReranker, filing, library

from kb_agent.config import LocalSettings
from kb_agent.llm.gateway import GatewayError
from kb_agent.qa.pipeline import QAPipeline
from kb_agent.retrieval import rewrite
from kb_agent.retrieval.companies import CompanyDirectory
from kb_agent.retrieval.interfaces import RetrievalError
from kb_agent.retrieval.models import model_fingerprint
from kb_agent.retrieval.service import RetrievalService, candidate_limit
from kb_agent.storage.qa_runs import RunStore


def reply(query, finish="stop", **extra):
    content = json.dumps(dict(query=query, **extra), ensure_ascii=False)
    return {"choices": [{"finish_reason": finish, "message": {"content": content}}]}


def directory():
    return CompanyDirectory(filing("a") + filing("b"))


def test_the_request_sends_the_question_today_and_the_company_names_only():
    payload = rewrite.build_payload(
        "甲乙去年赚了多少？", ["丙丁汽车", "甲乙新能", "甲乙新能"], "2026-11-01", "m"
    )
    assert payload["messages"][0]["content"] == rewrite.PROMPT
    data = json.loads(payload["messages"][1]["content"])
    assert data == dict(
        question="甲乙去年赚了多少？", today="2026-11-01", companies=["丙丁汽车", "甲乙新能"]
    )
    schema = payload["response_format"]["json_schema"]["schema"]
    assert schema["required"] == ["query"] and payload["temperature"] == 0
    for bad in (
        ("", ["甲乙新能"], "2026-11-01"),
        ("问题", "甲乙新能", "2026-11-01"),
        ("问题", [], "11/01"),
    ):
        with pytest.raises(ValueError):
            rewrite.build_payload(*bad, "m")


@pytest.mark.parametrize(
    ("question", "query", "expected"),
    [
        # A description resolved to a name, a relative year made explicit, the figure's own term.
        (
            "那家新能源公司去年赚了多少？",
            "甲乙新能 2025 年净利润",
            ("甲乙新能 2025 年净利润", None),
        ),
        ("JYNE 2025 年营收多少", "甲乙新能 2025 年营业收入", ("甲乙新能 2025 年营业收入", None)),
        (
            "甲乙新能 2025 年比去年增长多少",
            "甲乙新能 2025 年比 2024 年营业收入增长",
            ("甲乙新能 2025 年比 2024 年营业收入增长", None),
        ),
        ("甲乙新能 2025 年营业收入", "甲乙新能 2025 年营业收入", (None, "unchanged")),
        ("甲乙新能 2025 年营收", "丙丁汽车 2025 年营业收入", (None, "companies_changed")),
        ("甲乙新能和丙丁汽车的营收", "甲乙新能营业收入", (None, "companies_changed")),
        ("新能源公司的营收", "甲乙新能和丙丁汽车的营业收入", (None, "companies_added")),
        ("甲乙新能 2025 年营收", "甲乙新能营业收入", (None, "years_dropped")),
        ("甲乙新能的营收", "甲乙新能 2025 年营业收入", (None, "years_added")),
    ],
)
def test_a_rewrite_keeps_the_questions_companies_and_years(question, query, expected):
    assert rewrite.resolve(reply(query), question, directory()) == expected


def test_malformed_or_truncated_replies_are_discarded():
    d = directory()
    assert rewrite.resolve(reply("甲乙新能营业收入", finish="length"), "甲乙营收", d) == (
        None,
        "truncated",
    )
    assert rewrite.resolve(reply("甲乙新能营业收入", note="x"), "甲乙营收", d) == (
        None,
        "malformed",
    )
    assert rewrite.resolve({"choices": []}, "甲乙营收", d) == (None, "malformed")
    assert rewrite.resolve(reply("   "), "甲乙营收", d) == (None, "malformed")


def test_the_rewrite_leads_retrieval_and_reranking_and_the_questions_candidates_stay():
    repository = library()
    index, reranker = CompanyIndex(repository.chunks()), RecordingReranker()
    service = RetrievalService(repository, index, candidate_k=6, reranker=reranker)
    question = "那家新能源公司的营收是多少？"
    result = service.retrieve(question, 4, strategy="dense", rewrite="甲乙新能的营业收入")
    raw = json.loads(result._legacy_json)
    # The rewrite is searched first, then the question; the reranker scores against the rewrite.
    assert index.queries == ["甲乙新能的营业收入", question]
    assert raw["rewrite"] == "甲乙新能的营业收入" and raw["queries"] == ["甲乙新能的营业收入"]
    # The two pools share the usual 6 places, taken in turn: the reranker never gets more.
    assert reranker.calls == [("甲乙新能的营业收入", 6)]
    assert "rewritten for retrieval" in raw["method"]
    # Both queries' candidates are in the pool: company a's from the rewrite, b's from the question.
    assert len(raw["results"]) == 4
    assert result.metrics["candidate_count"] == 6 == candidate_limit(6, False)
    pool = {c["metadata"]["source_id"] for c in json.loads(result._legacy_json)["results"]}
    assert pool <= {"doc-a", "doc-b"}
    plain = service.retrieve(question, 4, strategy="dense")
    assert "rewrite" not in json.loads(plain._legacy_json)
    with pytest.raises(RetrievalError):
        service.retrieve(question, 4, strategy="hybrid", rewrite="甲乙新能的营业收入")


class RewritingGateway(FakeGateway):
    """Answers the rewrite request with ``query``, or fails it; everything else as before."""

    def __init__(self, query="甲乙新能 2025 年营业收入", fail=False):
        super().__init__()
        self.rewrites, self.query, self.fail = [], query, fail

    def complete_with_metadata(self, payload):
        if payload["response_format"]["json_schema"]["name"] != "query_rewrite_v1":
            return super().complete_with_metadata(payload)
        self.rewrites.append(deepcopy(payload))
        if self.fail:
            raise GatewayError("LLM_TIMEOUT")
        content = json.dumps(dict(query=self.query), ensure_ascii=False)
        return dict(choices=[dict(finish_reason="stop", message=dict(content=content))]), dict(
            input_tokens=30, output_budget=256, context_tokens=4096, preflight_ms=1, generation_ms=2
        )


class RewritingWorker(FakeWorker):
    def __init__(self):
        super().__init__()
        self.rewrites = []

    def company_names(self):
        return ["丙丁汽车", "甲乙新能"]

    def retrieve(self, question, rewrite=None):
        self.rewrites.append(rewrite)
        return super().retrieve(question)


def pipeline(tmp_path, gateway, mode):
    settings = LocalSettings(data_dir=tmp_path, query_rewrite=mode)
    worker = RewritingWorker()
    worker.start()
    worker.result["retrieval"] = dict(
        index=model_fingerprint(settings, ""),
        candidate_count=7,
        selected_count=1,
        retrieval_ms=1.0,
        rerank_ms=2.0,
        rerank_enabled=True,
    )
    return QAPipeline(worker, gateway, RunStore(tmp_path / "runs"), settings), worker


def test_the_fixed_flow_asks_for_a_rewrite_and_passes_it_to_retrieval(tmp_path):
    gateway = RewritingGateway()
    qa, worker = pipeline(tmp_path, gateway, "llm")
    answer = qa.answer("甲乙去年营收多少？")
    data = json.loads(gateway.rewrites[0]["messages"][1]["content"])
    assert data["question"] == "甲乙去年营收多少？" and data["companies"] == [
        "丙丁汽车",
        "甲乙新能",
    ]
    assert worker.rewrites == ["甲乙新能 2025 年营业收入"]
    run = RunStore(tmp_path / "runs").load(answer["request_id"])
    assert run["rewrite"] == dict(
        version=rewrite.VERSION, query="甲乙新能 2025 年营业收入", reason=None
    )
    # The answer request still carries the question as asked.
    assert (
        json.loads(gateway.calls[0]["messages"][1]["content"])["question"] == "甲乙去年营收多少？"
    )


def test_a_failed_or_unusable_rewrite_never_fails_the_question(tmp_path):
    for gateway, reason in (
        (RewritingGateway(fail=True), "call_failed:GatewayError"),
        (RewritingGateway(query="   "), "malformed"),
    ):
        qa, worker = pipeline(tmp_path / reason.replace(":", "-"), gateway, "llm")
        answer = qa.answer("甲乙去年营收多少？")
        assert answer["status"] == "supported" and worker.rewrites == [None]
        run = RunStore(tmp_path / reason.replace(":", "-") / "runs").load(answer["request_id"])
        assert run["rewrite"]["reason"] == reason and run["rewrite"]["query"] is None


def test_off_by_default_makes_no_rewrite_call(tmp_path):
    gateway = RewritingGateway()
    qa, worker = pipeline(tmp_path, gateway, "off")
    answer = qa.answer("甲乙去年营收多少？")
    assert gateway.rewrites == [] and worker.rewrites == [None]
    run = RunStore(tmp_path / "runs").load(answer["request_id"])
    assert run["query_rewrite"] == "off" and "rewrite" not in run
    assert LocalSettings(data_dir=tmp_path).query_rewrite == "off"


def test_the_library_checks_a_rewrite_it_is_given(tmp_path):
    repository = library()
    service = RetrievalService(repository, CompanyIndex(repository.chunks()), candidate_k=6)
    # A rewrite that swaps the company is discarded and the question searched as asked.
    result = service.retrieve("甲乙新能的营收", 4, strategy="dense", rewrite="丙丁汽车的营业收入")
    raw = json.loads(result._legacy_json)
    assert raw["rewrite_discarded"] == "companies_changed" and "rewrite" not in raw
    assert service.company_names() == ["丙丁汽车", "甲乙新能"]
