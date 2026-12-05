"""#1: vectors from an OpenAI-compatible embeddings endpoint, off by default."""

import hashlib
import json
import math
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kb_agent.config import LocalSettings
from kb_agent.retrieval import api_embedding
from kb_agent.retrieval.api_embedding import ApiEmbedding, post_embeddings, vectors
from kb_agent.retrieval.embedding import DesktopEmbedding, create_embedding
from kb_agent.retrieval.interfaces import RetrievalError
from kb_agent.retrieval.models import model_fingerprint, query_prompt

KEY = "KT_TEST_EMBEDDING_KEY"
REAL_PAUSE = api_embedding._pause


def settings(tmp_path, **values):
    return LocalSettings(
        data_dir=tmp_path,
        embedding_backend="api",
        embedding_api_key_env=KEY,
        **{"embedding_api_model": "BAAI/bge-m3", **values},
    )


def test_tokenizer_assets_can_be_verified_without_model_weights(tmp_path, monkeypatch):
    from kb_agent.asset_verification import (
        RETRIEVAL_ASSETS,
        AssetError,
        verify_embedding,
        verify_embedding_tokenizer,
    )

    data = b"synthetic tokenizer"
    pin = (len(data), hashlib.sha256(data).hexdigest())
    monkeypatch.setitem(
        RETRIEVAL_ASSETS, "bge-m3", {"files": {"tokenizer.json": pin, "pytorch_model.bin": pin}}
    )
    configured = settings(tmp_path, embedding_model_dir=tmp_path)
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_bytes(data)
    verify_embedding_tokenizer(configured)
    with pytest.raises(AssetError, match="EMBEDDING_INVALID"):
        verify_embedding(configured)
    tokenizer.write_bytes(data.upper())
    with pytest.raises(AssetError, match="EMBEDDING_INVALID"):
        verify_embedding_tokenizer(configured)


def vector(seed, scale=1.0):
    return [scale * ((seed * 7 + i) % 11 - 5) for i in range(1024)]


def reply(*rows):
    return json.dumps(
        dict(data=[dict(index=i, embedding=row) for i, row in rows], model="m")
    ).encode()


def test_the_api_backend_has_its_own_fingerprint_and_the_local_one_is_unchanged(tmp_path):
    local = LocalSettings(data_dir=tmp_path)
    before = model_fingerprint(local, query_prompt(local.embedding_model))
    assert "tokenizer" not in before and before["device"] == "cpu"
    api = model_fingerprint(settings(tmp_path), "")
    assert api["model"] == "BAAI/bge-m3" and api["device"] == api["dtype"] == "api"
    assert api["tokenizer"].startswith(before["model"]) and api["chunking"] == before["chunking"]
    assert api["sha256"] != before["sha256"]
    assert isinstance(create_embedding(local), DesktopEmbedding)
    assert isinstance(create_embedding(settings(tmp_path)), ApiEmbedding)


def test_a_reply_is_ordered_checked_and_normalized():
    rows = vectors(reply((1, vector(2, 3.0)), (0, vector(1))), 2)
    assert [round(sum(x * x for x in row), 9) for row in rows] == [1.0, 1.0]
    first = vector(1)
    norm = math.sqrt(sum(x * x for x in first))
    assert rows[0][:3] == [x / norm for x in first[:3]]
    bad = [
        reply((0, vector(1))),  # one row for two texts
        reply((0, vector(1)), (0, vector(2))),  # repeated index
        reply((0, vector(1)), (1, vector(1)[:512])),  # short vector
        reply((0, vector(1)), (1, [0.0] * 1024)),  # zero vector
        b'{"data": [{"index": 0, "embedding": [NaN]}]}',
        b"not json",
    ]
    for raw in bad:
        with pytest.raises(RetrievalError, match="RETRIEVAL_FAILED"):
            vectors(raw, 2)


class Provider:
    """A loopback endpoint: answers with the scripted statuses, then with vectors."""

    def __init__(self, statuses=()):
        self.statuses, self.requests = list(statuses), []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append((self.path, self.headers.get("Authorization"), body))
                status = outer.statuses.pop(0) if outer.statuses else 200
                payload = (
                    reply(*[(i, vector(i + 1)) for i in range(len(body["input"]))])
                    if status == 200
                    else b'{"error": "echo of the request"}'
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


@pytest.fixture(autouse=True)
def fast_retries(monkeypatch):
    monkeypatch.setattr(api_embedding, "_pause", lambda seconds: None)
    monkeypatch.setenv(KEY, "fake-key")


def test_a_request_carries_the_model_and_key_and_returns_vectors(tmp_path):
    provider = Provider()
    with provider as url:
        rows = post_embeddings(settings(tmp_path, embedding_api_base_url=url), ["甲", "乙"])
    assert len(rows) == 2 and all(len(row) == 1024 for row in rows)
    [(path, auth, body)] = provider.requests
    assert path == "/v1/embeddings" and auth == "Bearer fake-key"
    assert body == dict(model="BAAI/bge-m3", input=["甲", "乙"], encoding_format="float")


def test_rate_limits_and_server_errors_are_retried_twice_then_fail(tmp_path):
    provider = Provider([429, 503])
    with provider as url:
        rows = post_embeddings(settings(tmp_path, embedding_api_base_url=url), ["甲"])
    assert len(rows) == 1 and len(provider.requests) == 3
    failing = Provider([500, 502, 504])
    with failing as url, pytest.raises(RetrievalError, match="RETRIEVAL_FAILED"):
        post_embeddings(settings(tmp_path, embedding_api_base_url=url), ["甲"])
    assert len(failing.requests) == 3


def test_an_auth_failure_is_not_retried(tmp_path):
    provider = Provider([401])
    with provider as url, pytest.raises(RetrievalError, match="RETRIEVAL_FAILED"):
        post_embeddings(settings(tmp_path, embedding_api_base_url=url), ["甲"])
    assert len(provider.requests) == 1


def test_no_key_or_a_plain_http_remote_endpoint_never_connects(tmp_path, monkeypatch):
    provider = Provider()
    with provider as url:
        monkeypatch.delenv(KEY)
        with pytest.raises(RetrievalError, match="RETRIEVAL_FAILED"):
            post_embeddings(settings(tmp_path, embedding_api_base_url=url), ["甲"])
    with pytest.raises(RetrievalError, match="RETRIEVAL_FAILED"):
        post_embeddings(settings(tmp_path, embedding_api_base_url="http://203.0.113.9/v1"), ["甲"])
    assert provider.requests == []


class Tokens:
    def encode(self, text, add_special_tokens=True, verbose=False):
        return list(range(len(text) + (2 if add_special_tokens else 0)))


def test_batches_go_out_concurrently_and_come_back_in_order(tmp_path):
    seen = []

    def post(local, batch):
        seen.append(list(batch))
        return [[float(len(text))] + [1.0] * 1023 for text in batch]

    embedding = ApiEmbedding(
        settings(tmp_path, embedding_api_batch=2, embedding_api_concurrency=3), post=post
    )
    embedding._tokenizer = Tokens()
    texts = ["a" * n for n in range(1, 8)]
    rows = embedding.encode_documents(texts)
    assert [row[0] for row in rows] == [float(n) for n in range(1, 8)]
    assert sorted(len(batch) for batch in seen) == [1, 2, 2, 2]
    query = embedding.encode_query("问题")
    assert seen[-1] == ["问题"] and len(query) == 1024
    with pytest.raises(RetrievalError, match="QUESTION_TOO_LONG"):
        embedding.encode_query("长" * 8191)


def test_the_chunks_are_the_local_backends_chunks(tmp_path):
    local = LocalSettings(data_dir=tmp_path)
    if not (Path(local.embedding_model_dir) / "tokenizer.json").is_file():
        pytest.skip("local BGE-M3 files not present")
    pytest.importorskip("sentence_transformers")
    records = [
        dict(
            source="自编.pdf",
            source_id="s1",
            location=f"第 {n} 页",
            text=("自编公司营业收入 12.3 亿元，同比增长 25.00%。\n" * 40) + "  ",
        )
        for n in range(1, 4)
    ]
    api = ApiEmbedding(settings(tmp_path, embedding_api_base_url="https://example.invalid/v1"))
    assert api.chunk_records(records) == DesktopEmbedding(local).chunk_records(records)


def test_a_huge_number_is_a_failed_reply_and_the_provider_is_in_the_fingerprint(tmp_path):
    raw = b'{"data": [{"index": 0, "embedding": [1' + b"0" * 400 + b"]}]}"
    with pytest.raises(RetrievalError, match="RETRIEVAL_FAILED"):
        vectors(raw, 1)
    one = model_fingerprint(settings(tmp_path, embedding_api_base_url="https://a.example/v1"), "")
    two = model_fingerprint(settings(tmp_path, embedding_api_base_url="https://b.example/v1"), "")
    assert one["revision"] == "api:a.example" and one["sha256"] != two["sha256"]


def test_a_stopped_request_ends_the_retries(tmp_path, monkeypatch):
    from kb_agent.retrieval.checkpoints import checkpoints

    class Stopped(Exception):
        pass

    calls = []

    def check():
        calls.append(1)
        if len(calls) > 1:  # the first attempt goes out, then the request is stopped
            raise Stopped

    monkeypatch.setattr(api_embedding, "_pause", REAL_PAUSE)  # the fixture stubbed it
    provider = Provider([503, 503, 503])
    with provider as url, checkpoints(check), pytest.raises(Stopped):
        post_embeddings(settings(tmp_path, embedding_api_base_url=url), ["甲"])
    assert len(provider.requests) == 1


def test_qwen3_settings_name_their_prompt_and_size_and_the_defaults_change_nothing(tmp_path):
    default = model_fingerprint(settings(tmp_path), "")
    explicit = model_fingerprint(
        settings(tmp_path, embedding_api_dimensions=1024, embedding_api_query_prompt="none"), ""
    )
    assert explicit == default
    qwen = model_fingerprint(
        settings(
            tmp_path,
            embedding_api_model="Qwen/Qwen3-Embedding-8B",
            embedding_api_dimensions=4096,
            embedding_api_query_prompt="qwen3",
        ),
        "",
    )
    assert qwen["dimensions"] == 4096 and qwen["query_prompt"].startswith("Instruct: ")
    assert qwen["sha256"] != default["sha256"]


def test_a_qwen3_question_carries_the_instruction_and_its_size_is_checked(tmp_path, monkeypatch):
    sent = []

    def post(settings_, texts):
        sent.append(list(texts))
        return vectors(
            reply(*[(i, [1.0] * settings_.embedding_api_dimensions) for i in range(len(texts))]),
            len(texts),
            settings_.embedding_api_dimensions,
        )

    configured = settings(
        tmp_path,
        embedding_api_model="Qwen/Qwen3-Embedding-8B",
        embedding_api_dimensions=4096,
        embedding_api_query_prompt="qwen3",
    )
    embedding = ApiEmbedding(configured, post=post)
    monkeypatch.setattr(embedding, "_load", lambda: None)
    embedding._tokenizer = Tokens()
    assert len(embedding.encode_query("营业收入是多少")) == 4096
    assert len(embedding.encode_documents(["营业收入 1,234.00"])[0]) == 4096
    assert sent[0][0].startswith("Instruct: ") and sent[0][0].endswith("Query:营业收入是多少")
    assert sent[1] == ["营业收入 1,234.00"]  # documents carry no instruction
    with pytest.raises(RetrievalError, match="RETRIEVAL_FAILED"):
        vectors(reply((0, vector(1))), 1, 4096)  # a 1024-wide reply for a 4096 model
