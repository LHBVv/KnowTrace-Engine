"""#98: reranking scores from a hosted rerank endpoint, off by default."""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kb_agent.config import LocalSettings
from kb_agent.retrieval import api_embedding
from kb_agent.retrieval.api_rerank import ApiReranker, create_reranker, scores_from
from kb_agent.retrieval.interfaces import RetrievalError
from kb_agent.retrieval.models import QwenReranker, ranked_indices

KEY = "KT_TEST_RERANK_KEY"


def settings(tmp_path, **values):
    return LocalSettings(
        data_dir=tmp_path,
        reranker_backend="api",
        reranker_api_model="Qwen/Qwen3-Reranker-0.6B",
        reranker_api_key_env=KEY,
        **values,
    )


def reply(*pairs):
    return json.dumps(dict(results=[dict(index=i, relevance_score=s) for i, s in pairs])).encode()


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(api_embedding, "_pause", lambda seconds: None)
    monkeypatch.setenv(KEY, "fake-key")


def test_the_factory_keeps_the_local_model_by_default(tmp_path, monkeypatch):
    built = []
    monkeypatch.setattr(
        "kb_agent.retrieval.models.QwenReranker", lambda value: built.append(value) or "local"
    )
    assert create_reranker(LocalSettings(data_dir=tmp_path)) == "local" and built
    assert isinstance(create_reranker(settings(tmp_path)), ApiReranker)
    assert QwenReranker is not ApiReranker


def test_scores_come_back_in_input_order_and_are_checked():
    assert scores_from(reply((2, 0.1), (0, 0.9), (1, -3)), 3) == [0.9, -3.0, 0.1]
    bad = [
        reply((0, 0.9)),  # one score for two texts
        reply((0, 0.9), (0, 0.8)),  # repeated index
        reply((0, 0.9), (2, 0.8)),  # index out of range
        reply((0, 0.9), (1, True)),  # a boolean is not a score
        b'{"results": [{"index": 0, "relevance_score": NaN}, {"index": 1, "relevance_score": 1}]}',
        b'{"results": [{"index": 0, "relevance_score": 1' + b"0" * 400 + b"}]}",
        b"not json",
    ]
    for raw in bad:
        with pytest.raises(RetrievalError, match="RETRIEVAL_FAILED"):
            scores_from(raw, 2)


class Provider:
    def __init__(self, statuses=()):
        self.statuses, self.requests = list(statuses), []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append((self.path, self.headers.get("Authorization"), body))
                status = outer.statuses.pop(0) if outer.statuses else 200
                count = len(body["documents"])
                payload = (
                    reply(*[(i, float(count - i)) for i in reversed(range(count))])
                    if status == 200
                    else b'{"error": "echo"}'
                )
                self.send_response(status)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def __exit__(self, *_):
        self.server.shutdown()
        self.server.server_close()


def test_a_rerank_request_carries_the_model_query_and_documents(tmp_path):
    provider = Provider([503])
    with provider as url:
        reranker = ApiReranker(settings(tmp_path, reranker_api_base_url=url))
        scores = reranker.score("营业收入是多少", ["甲", "乙", "丙"])
    assert scores == [3.0, 2.0, 1.0] and ranked_indices(scores, 3) == [0, 1, 2]
    assert len(provider.requests) == 2  # one 503, retried
    path, auth, body = provider.requests[-1]
    assert path == "/v1/rerank" and auth == "Bearer fake-key"
    assert body == dict(
        model="Qwen/Qwen3-Reranker-0.6B",
        query="营业收入是多少",
        documents=["甲", "乙", "丙"],
        top_n=3,
        return_documents=False,
    )
    assert reranker.score("问题", []) == []
    with pytest.raises(ValueError, match="RERANK_INVALID"):
        reranker.score("问题", ["x"] * 21)


def test_no_key_or_an_auth_failure_never_scores(tmp_path, monkeypatch):
    provider = Provider([401])
    with provider as url:
        reranker = ApiReranker(settings(tmp_path, reranker_api_base_url=url))
        with pytest.raises(RetrievalError, match="RETRIEVAL_FAILED"):
            reranker.score("问题", ["甲"])
        monkeypatch.delenv(KEY)
        with pytest.raises(RetrievalError, match="RETRIEVAL_FAILED"):
            reranker.score("问题", ["甲"])
    assert len(provider.requests) == 1  # the auth failure is not retried, no key never sends
