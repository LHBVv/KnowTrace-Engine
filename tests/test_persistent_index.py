"""Synthetic persistence contracts; Chroma itself is tested in isolated children."""

import hashlib
import json
import math
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.retrieval import embedding, keyword, persistent
from kb_agent.retrieval.interfaces import RetrievalError
from kb_agent.retrieval.service import RetrievalService
from kb_agent.storage.catalog import Catalog
from kb_agent.storage.database import StorageError


class SyntheticEmbedding:
    def __init__(self):
        self.document_calls = 0
        self.query_calls = 0
        self.fingerprint = dict(
            model="synthetic",
            revision="1",
            dimensions=3,
            query_prompt="",
            normalize=True,
            chunking="synthetic-v1",
            max_tokens=8192,
            dtype="float32",
            device="cpu",
        )
        self.rehash()

    def rehash(self):
        fields = {k: v for k, v in self.fingerprint.items() if k != "sha256"}
        self.fingerprint["sha256"] = hashlib.sha256(
            json.dumps(fields, ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()

    @staticmethod
    def vector(text):
        return [1.0, 0.0, 0.0] if "库存" in text else [0.0, 1.0, 0.0]

    def encode_documents(self, texts):
        self.document_calls += 1
        return [self.vector(text) for text in texts]

    def encode_query(self, query):
        self.query_calls += 1
        return self.vector(query)


def make_snapshot(data_dir, embedder, texts=None, *, digest="a" * 64):
    with Catalog(data_dir, initialize=True) as catalog:
        source = catalog.register_source(data_dir / "synthetic-source-never-opened")
        doc = catalog.register_document(source.source_id, "self-authored.txt")
        doc = catalog.record_version(
            doc.doc_id,
            digest,
            parser_version="synthetic-v1",
            chunker_version=embedder.fingerprint["chunking"],
            embedding_version=embedder.fingerprint["sha256"],
        )
        rows = [
            dict(
                source="self-authored",
                source_id="legacy",
                source_path="never-open",
                location=f"第{i}段",
                text=text,
            )
            for i, text in enumerate(
                texts or ("库存治理要求记录 AX-17 编号与数量。", "报销流程由负责人审批。"), 1
            )
        ]
        chunks = [
            dict(
                id=f"legacy-{i}",
                text=row["text"],
                metadata={**{k: v for k, v in row.items() if k != "text"}, "chunk": 1},
            )
            for i, row in enumerate(rows)
        ]
        catalog.publish_content(
            doc.doc_id, expected_revision=doc.current_revision, records=rows, chunks=chunks
        )
        return catalog.snapshot()


class FakeCollection:
    def __init__(self, metadata, configuration):
        self.metadata, self.configuration_json = metadata, configuration
        self.vectors = {}

    def add(self, *, ids, embeddings):
        self.vectors.update(zip(ids, embeddings, strict=True))

    def count(self):
        return len(self.vectors)

    def get(self, *, ids, include):
        assert include == ["embeddings"]
        found = [id for id in ids if id in self.vectors]
        return {"ids": found, "embeddings": [self.vectors[id] for id in found]}

    def query(self, *, query_embeddings, n_results, include):
        assert include == ["distances"]
        ranked = sorted(
            (1 - sum(a * b for a, b in zip(v, query_embeddings[0], strict=True)), id)
            for id, v in self.vectors.items()
        )[:n_results]
        return dict(ids=[[id for _, id in ranked]], distances=[[d for d, _ in ranked]])


class FakeClient:
    def __init__(self, factory, path):
        self.factory, self.path, self.closed = factory, path, False

    def create_collection(self, name, *, embedding_function, metadata, configuration):
        assert embedding_function is None
        collection = FakeCollection(metadata, configuration)
        self.factory.collections[self.path] = collection
        return collection

    def get_collection(self, name, *, embedding_function):
        assert embedding_function is None
        return self.factory.collections[self.path]

    def close(self):
        self.closed = True


class FakeFactory:
    def __init__(self):
        self.clients, self.collections = [], {}

    def __call__(self, path):
        path.mkdir(parents=True, exist_ok=True)
        (path / "chroma.sqlite3").touch()
        client = FakeClient(self, path)
        self.clients.append(client)
        return client


@pytest.fixture
def setup(tmp_path):
    encoder = SyntheticEmbedding()
    repo = make_snapshot(tmp_path, encoder)
    factory = FakeFactory()
    return persistent.IndexStore(tmp_path, client_factory=factory), repo, encoder, factory


def test_reopen_reuses_documents_and_canonical_citations(setup):
    store, repo, encoder, factory = setup
    with store.build(repo, encoder) as index:
        assert not index.reused and index.corpus_id == repo.corpus_id
        dense = index.search("库存", 1)
        sparse = index.keyword_search("AX-17", 1)
        assert dense[0].chunk_id == sparse[0].chunk_id
        assert dense[0].score_type == "cosine_distance" and sparse[0].score_type == "bm25"
        service = RetrievalService(repo, index)
        result = service.retrieve("库存", 1, strategy="dense")
        assert result.evidence[0].chunk_id == dense[0].chunk_id
        citation = result.citation(result.evidence[0].evidence_id, snapshot_id=result.snapshot_id)
        assert citation.supporting_quote == repo.get_chunk(dense[0].chunk_id)["text"]
    assert all(c.closed for c in factory.clients)
    assert encoder.document_calls == 1
    with store.build(repo, encoder) as again:
        assert again.reused and again.search("库存", 1) == dense
    assert encoder.document_calls == 1
    with pytest.raises(RetrievalError, match="RETRIEVAL_CLOSED"):
        again.keyword_search("库存")


def test_changed_snapshot_only_encodes_new_text_and_deduplicates_exact_text(setup, monkeypatch):
    store, repo, encoder, _ = setup
    store.build(repo, encoder).close()
    texts = [c["text"] for c in repo.chunks()]
    updated = make_snapshot(
        store.root.parent.parent, encoder, texts + ["新增自编片段", "新增自编片段"], digest="b" * 64
    )
    seen, progress = [], []
    encode = encoder.encode_documents
    monkeypatch.setattr(
        encoder, "encode_documents", lambda batch: (seen.extend(batch), encode(batch))[1]
    )
    store.progress = lambda *args: progress.append(args)
    store.build(updated, encoder).close()
    assert seen == ["新增自编片段"]
    assert progress[-1] == ("ready", 4, 4, 3)
    assert all(0 <= reused <= done <= total for _, done, total, reused in progress)


def test_interrupted_index_reuses_committed_vector_batches(tmp_path, monkeypatch):
    encoder, factory = SyntheticEmbedding(), FakeFactory()
    repo = make_snapshot(tmp_path, encoder, [f"自编片段 {i}" for i in range(17)])
    store = persistent.IndexStore(tmp_path, client_factory=factory)
    original, seen = encoder.encode_documents, []

    def fail_second(texts):
        if encoder.document_calls == 1:
            raise RuntimeError("private details")
        return original(texts)

    monkeypatch.setattr(encoder, "encode_documents", fail_second)
    with pytest.raises(StorageError, match="INDEX_EMBEDDING_FAILED"):
        store.build(repo, encoder)
    monkeypatch.setattr(
        encoder, "encode_documents", lambda texts: (seen.extend(texts), original(texts))[1]
    )
    store.build(repo, encoder).close()
    assert len(seen) == 9
    assert seen == [c["text"] for c in repo.chunks()][8:]


@pytest.mark.parametrize(("device", "steps"), [("cpu", [8] * 8 + [6]), ("cuda", [64, 6])])
def test_build_steps_stay_short_on_the_cpu_and_grow_on_the_gpu(tmp_path, device, steps):
    # #75: with steps of 8 a GPU build spent most of its time committing, not encoding.
    encoder, factory = SyntheticEmbedding(), FakeFactory()
    encoder.fingerprint["device"] = device
    encoder.rehash()
    repo = make_snapshot(tmp_path, encoder, [f"自编片段 {i}" for i in range(70)])
    seen, original = [], encoder.encode_documents
    encoder.encode_documents = lambda texts: (seen.append(len(texts)), original(texts))[1]
    persistent.IndexStore(tmp_path, client_factory=factory).build(repo, encoder).close()
    assert seen == steps


def test_vector_cache_is_bound_to_fingerprint_and_rejects_bad_rows(tmp_path):
    encoder = SyntheticEmbedding()
    cache = persistent.VectorCache(tmp_path, encoder.fingerprint)
    key = cache.key("self-authored")
    cache.put({key: [1.0, 0.0, 0.0]})
    assert cache.get(key) == [1.0, 0.0, 0.0]
    other_key = cache.key("other-self-authored")
    cache.connection.execute("UPDATE vectors SET key=? WHERE key=?", (other_key, key))
    cache.connection.commit()
    assert cache.get(other_key) is None
    cache.put({key: [1.0, 0.0, 0.0]})
    cache.close()
    encoder.fingerprint["revision"] = "2"
    encoder.rehash()
    other = persistent.VectorCache(tmp_path, encoder.fingerprint)
    assert other.key("self-authored") != key
    assert other.get(other.key("self-authored")) is None
    other.close()


@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt])
def test_failed_rebuild_preserves_previous_ready_reference(setup, monkeypatch, failure):
    store, repo, encoder, _ = setup
    store.build(repo, encoder).close()
    ref = next((store.root / "refs").glob("*.json"))
    before = ref.read_bytes()

    def fail(*args):
        raise failure("private synthetic details")

    monkeypatch.setattr(encoder, "encode_documents", fail)
    with pytest.raises(StorageError if failure is RuntimeError else KeyboardInterrupt) as caught:
        store.build(repo, encoder, rebuild=True)
    if failure is RuntimeError:
        assert "private" not in str(caught.value)
    assert ref.read_bytes() == before
    with store.open(repo, encoder) as old:
        assert old.search("库存", 1)


def test_failed_first_build_never_publishes_reference(setup, monkeypatch):
    store, repo, encoder, factory = setup
    monkeypatch.setattr(persistent, "build_keyword", lambda *a: (_ for _ in ()).throw(ValueError()))
    with pytest.raises(StorageError, match="INDEX_BUILD_FAILED"):
        store.build(repo, encoder)
    assert all(c.closed for c in factory.clients)
    assert not (store.root / "refs").exists()
    with pytest.raises(StorageError, match="INDEX_NOT_BUILT"):
        store.open(repo, encoder)


def test_atomic_publication_failure_keeps_old_generation_usable(setup, monkeypatch):
    store, repo, encoder, factory = setup
    store.build(repo, encoder).close()
    ref = next((store.root / "refs").glob("*.json"))
    before = ref.read_bytes()

    def fail(source, destination):
        raise PermissionError("synthetic failure")

    monkeypatch.setattr(persistent.os, "replace", fail)
    with pytest.raises(StorageError, match="INDEX_BUILD_FAILED"):
        store.build(repo, encoder, rebuild=True)
    assert ref.read_bytes() == before and all(c.closed for c in factory.clients)
    with store.open(repo, encoder) as old:
        assert old.keyword_search("库存")


def test_failed_close_attempts_both_resources_and_can_be_retried(setup, monkeypatch):
    store, repo, encoder, factory = setup
    index = store.build(repo, encoder)
    original = index._keyword.close
    attempts = []

    def fail_once():
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("private synthetic SDK detail")
        original()

    monkeypatch.setattr(index._keyword, "close", fail_once)
    with pytest.raises(RetrievalError, match="RETRIEVAL_FAILED") as caught:
        index.close()
    assert "private" not in str(caught.value) and all(c.closed for c in factory.clients)
    with pytest.raises(RetrievalError, match="RETRIEVAL_CLOSED"):
        index.search("库存")
    index.close()
    assert len(attempts) == 2


def test_cleanup_failure_preserves_primary_storage_error(setup, monkeypatch):
    store, repo, encoder, factory = setup
    store.build(repo, encoder).close()
    next(iter(factory.collections.values())).metadata = {"binding": "bad"}

    def close_error(self):
        raise RuntimeError("private synthetic SDK detail")

    monkeypatch.setattr(FakeClient, "close", close_error)
    with pytest.raises(StorageError, match="INDEX_CONTENT_INVALID") as caught:
        store.open(repo, encoder)
    assert "private" not in str(caught.value)


def test_validation_spans_pages_and_second_embedding_batch_failure(tmp_path, monkeypatch):
    encoder, factory = SyntheticEmbedding(), FakeFactory()
    repo = make_snapshot(tmp_path, encoder, [f"自编库存 {i}" for i in range(513)])
    store = persistent.IndexStore(tmp_path, client_factory=factory)
    with store.build(repo, encoder) as index:
        assert len(index.search("库存", 100)) == 100
    assert encoder.document_calls == 65
    original = encoder.encode_documents

    def fail_on_second(texts):
        if encoder.document_calls == 66:
            raise RuntimeError("synthetic failed batch")
        return original(texts)

    monkeypatch.setattr(encoder, "encode_documents", fail_on_second)
    with pytest.raises(StorageError):
        store.build(repo, encoder, rebuild=True)
    with store.open(repo, encoder) as index:
        assert len(index.search("库存", 100)) == 100


@pytest.mark.parametrize(
    "result",
    [
        dict(ids=[["unknown"]], distances=[[0.0]]),
        dict(ids=[[]], distances=[[]]),
        dict(ids=[["known"]], distances=[[float("nan")]]),
    ],
)
def test_invalid_backend_search_result_is_controlled(setup, monkeypatch, result):
    store, repo, encoder, _ = setup
    with store.build(repo, encoder) as index:
        if result["ids"] == [["known"]]:
            result["ids"] = [[repo.chunks()[0]["id"]]]
        monkeypatch.setattr(index._collection, "query", lambda **kw: result)
        with pytest.raises(RetrievalError, match="RETRIEVAL_FAILED"):
            index.search("库存", 1)


@pytest.mark.parametrize(
    "field,value",
    [
        ("revision", "2"),
        ("dimensions", 4),
        ("query_prompt", "new:"),
        ("chunking", "other"),
        ("device", "cuda"),  # #75: switching devices needs a new index
    ],
)
def test_model_change_cannot_reuse_same_dimension_or_other_specs(setup, field, value):
    store, repo, encoder, _ = setup
    store.build(repo, encoder).close()
    encoder.fingerprint[field] = value
    encoder.rehash()
    with pytest.raises(StorageError, match="INDEX_FINGERPRINT_MISMATCH"):
        store.open(repo, encoder)


def test_changed_corpus_does_not_reuse_old_index(setup, tmp_path):
    store, repo, encoder, _ = setup
    store.build(repo, encoder).close()
    with Catalog(tmp_path) as catalog:
        catalog._connection.execute(
            "UPDATE documents SET deleted=1 WHERE doc_id=?", (repo.records()[0]["doc_id"],)
        )
        catalog._connection.commit()
        empty = catalog.snapshot()
    with pytest.raises(StorageError, match="INDEX_NOT_BUILT"):
        store.open(empty, encoder)
    with store.build(empty, encoder) as index:
        assert index.search("库存") == index.keyword_search("库存") == ()
    assert encoder.document_calls == 1


@pytest.mark.parametrize(
    "damage",
    [
        "missing-db",
        "metadata",
        "ids",
        "metric",
        "stored-embedding",
        "conflicting-index",
        "keyword",
        "ref",
        "nested-ref",
        "nan-vector",
        "changed-vector",
        "short-vector",
    ],
)
def test_corrupt_published_data_fails_closed_without_automatic_rebuild(setup, damage):
    store, repo, encoder, factory = setup
    store.build(repo, encoder).close()
    path, collection = next(iter(factory.collections.items()))
    if damage == "missing-db":
        (path / "chroma.sqlite3").unlink()
    elif damage == "metadata":
        collection.metadata = {"binding": "wrong"}
    elif damage == "ids":
        collection.vectors["unexpected"] = collection.vectors.pop(next(iter(collection.vectors)))
    elif damage == "metric":
        collection.configuration_json = {"hnsw": {"space": "l2"}}
    elif damage == "stored-embedding":
        collection.configuration_json["embedding_function"] = {"name": "unexpected"}
    elif damage == "conflicting-index":
        collection.configuration_json["spann"] = {}
    elif damage == "keyword":
        with sqlite3.connect(path.parent / "keyword.sqlite3") as connection:
            connection.execute("UPDATE postings SET tf=tf+1")
    elif damage == "nested-ref":
        next((store.root / "refs").glob("*.json")).write_text("[" * 15000 + "0" + "]" * 15000)
    elif damage.endswith("vector"):
        collection.vectors[next(iter(collection.vectors))] = {
            "nan-vector": [float("nan"), 0, 0],
            "changed-vector": [0, 0, 1],
            "short-vector": [1, 0],
        }[damage]
    else:
        next((store.root / "refs").glob("*.json")).write_text('{"generation":"../outside"}')
    calls = len(factory.clients)
    with pytest.raises(StorageError):
        store.build(repo, encoder)
    assert encoder.document_calls == 1
    if damage in {"missing-db", "keyword", "ref", "nested-ref"}:
        assert len(factory.clients) == calls
    with store.build(repo, encoder, rebuild=True) as repaired:
        assert not repaired.reused and repaired.search("库存")


@pytest.mark.parametrize(
    "vector", [[0, 0, 0], [1, 0], [float("nan"), 0, 0], [True, 0, 0], [2, 0, 0]]
)
def test_invalid_vectors_never_publish(setup, monkeypatch, vector):
    store, repo, encoder, _ = setup
    monkeypatch.setattr(encoder, "encode_documents", lambda texts: [vector] * len(texts))
    with pytest.raises(StorageError, match="INDEX_VECTOR_INVALID"):
        store.build(repo, encoder)
    assert not (store.root / "refs").exists()


def test_changed_fingerprint_during_build_never_publishes(setup, monkeypatch):
    store, repo, encoder, _ = setup
    original = encoder.encode_documents

    def change(texts):
        encoder.fingerprint["revision"] = "changed"
        return original(texts)

    monkeypatch.setattr(encoder, "encode_documents", change)
    with pytest.raises(StorageError, match="INDEX_FINGERPRINT_MISMATCH"):
        store.build(repo, encoder)
    assert not (store.root / "refs").exists()
    encoder.fingerprint["revision"] = "1"
    monkeypatch.setattr(encoder, "encode_documents", original)
    before = encoder.document_calls
    store.build(repo, encoder).close()
    assert encoder.document_calls == before + 1  # Failed attempt did not poison old keys.


@pytest.mark.parametrize("rebuild", [False, True])
def test_corrupt_optional_vector_cache_does_not_block_build(setup, rebuild):
    store, repo, encoder, _ = setup
    store.root.mkdir(parents=True, exist_ok=True)
    cache = store.root / "vector-cache.sqlite3"
    invalid = b"synthetic invalid sqlite cache"
    cache.write_bytes(invalid)
    with store.build(repo, encoder, rebuild=rebuild) as index:
        assert index.search("库存", 1)
    assert cache.read_bytes() == invalid
    with store.open(repo, encoder) as index:
        assert index.search("库存", 1)


def test_fingerprint_hash_and_size_checked_before_writes(setup):
    store, repo, encoder, factory = setup
    encoder.fingerprint["sha256"] = "bad"
    with pytest.raises(StorageError, match="INDEX_SPEC_INVALID"):
        store.build(repo, encoder)
    encoder.fingerprint["query_prompt"] = "x" * persistent.MAX_REF_BYTES
    encoder.rehash()
    # Empty corpus permits testing manifest limits independently of record binding.
    with Catalog(store.root.parents[1]) as catalog:
        catalog._connection.execute(
            "UPDATE documents SET deleted=1 WHERE doc_id=?", (repo.records()[0]["doc_id"],)
        )
        catalog._connection.commit()
        empty = catalog.snapshot()
    with pytest.raises(StorageError, match="INDEX_SPEC_INVALID"):
        store.build(empty, encoder)
    assert not factory.clients


def hosted(encoder, **changes):
    """The fingerprint shape models.model_fingerprint gives a hosted embedding (#1)."""
    encoder.fingerprint.update(
        model="BAAI/bge-m3",
        revision="api:api.example.invalid",
        dtype="api",
        device="api",
        tokenizer="BAAI/bge-m3@synthetic",
    )
    encoder.fingerprint.update(changes)
    encoder.fingerprint = {k: v for k, v in encoder.fingerprint.items() if v is not None}
    encoder.rehash()
    return encoder


def test_a_hosted_embedding_fingerprint_builds_an_index(tmp_path):
    # 11/02: the first real import with embedding_backend = "api" failed INDEX_SPEC_INVALID.
    encoder = hosted(SyntheticEmbedding())
    store = persistent.IndexStore(tmp_path, client_factory=FakeFactory())
    with store.build(make_snapshot(tmp_path, encoder), encoder) as index:
        assert index.search("库存", 1)


def test_a_hosted_build_sends_its_chunks_in_big_steps(tmp_path):
    # One step of 256 lets the hosted client run its batches concurrently; steps of 8 sent
    # one small request at a time (11/02: about 2 chunks a second on a real import).
    encoder = hosted(SyntheticEmbedding())
    texts = [f"库存治理第{i}条" for i in range(40)]
    store = persistent.IndexStore(tmp_path, client_factory=FakeFactory())
    with store.build(make_snapshot(tmp_path, encoder, texts), encoder):
        pass
    assert encoder.document_calls == 1


@pytest.mark.parametrize(
    "changes",
    [
        dict(tokenizer=None),  # a hosted model must name the tokenizer of its chunks
        dict(tokenizer=""),
        dict(dtype="float32"),
        dict(device="cpu"),  # a local device with the hosted tokenizer field
    ],
)
def test_a_half_hosted_fingerprint_is_refused(tmp_path, changes):
    encoder = hosted(SyntheticEmbedding(), **changes)
    store = persistent.IndexStore(tmp_path, client_factory=FakeFactory())
    with pytest.raises(StorageError, match="INDEX_SPEC_INVALID"):
        store.build(make_snapshot(tmp_path, encoder), encoder)


def test_tokenization_and_hand_computed_bm25_survive_reopen(tmp_path, monkeypatch):
    assert list(keyword.tokens("库存治理 库 ＡＸ-１７ X 2026 a_b/v2.1")) == [
        "库存",
        "存治",
        "治理",
        "库",
        "ax-17",
        "x",
        "2026",
        "a_b/v2.1",
    ]
    path = tmp_path / "keyword.sqlite3"
    chunks = [
        dict(id="a", text="apple apple banana"),
        dict(id="b", text="banana"),
        dict(id="c", text="!!!"),
    ]
    keyword.build_keyword(path, chunks, "binding")
    original = keyword.tokens

    def query_only(text):
        assert text not in [c["text"] for c in chunks]
        return original(text)

    monkeypatch.setattr(keyword, "tokens", query_only)
    index = keyword.KeywordIndex(path, binding="binding", chunk_ids=["a", "b", "c"])
    hits = index.search("apple")
    expected = math.log(1 + 2.5 / 1.5) * 2 * 2.2 / (2 + 1.2 * (0.25 + 0.75 * 3 / (4 / 3)))
    assert hits[0].score == pytest.approx(expected)
    assert hits == index.search("apple apple")
    assert index.search("' OR 1=1 --") == ()
    assert index.search("未知编号") == ()
    index.close()
    index.close()


@pytest.mark.parametrize(
    "query,k,code",
    [
        (" ", 5, "RETRIEVAL_INVALID"),
        ("x", True, "RETRIEVAL_INVALID"),
        ("x", 101, "RETRIEVAL_INVALID"),
        ("a" * 1001, 1, "QUESTION_TOO_LONG"),
    ],
)
def test_query_bounds_apply_to_both_indexes(setup, query, k, code):
    store, repo, encoder, _ = setup
    with store.build(repo, encoder) as index:
        for search in (index.search, index.keyword_search):
            with pytest.raises(RetrievalError, match=code):
                search(query, k)


@pytest.mark.parametrize("model_name", ["bge-m3", "qwen3-embedding-0.6b"])
def test_desktop_embedding_is_lazy_and_applies_only_query_prompt(monkeypatch, model_name):
    calls, loads = [], []

    class Result(list):
        def tolist(self):
            return list(self)

    class Model:
        max_seq_length = 8192
        tokenizer = SimpleNamespace(encode=lambda text, **kw: list(text))

        def encode(self, texts, **kwargs):
            calls.append((texts, kwargs))
            return Result([[1.0, 0.0]] * len(texts))

    def load(settings):
        loads.append(settings)
        return Model(), embedding.query_prompt(settings.embedding_model)

    monkeypatch.setattr(embedding, "load_desktop_embedding", load)
    encoder = embedding.DesktopEmbedding(SimpleNamespace(embedding_model=model_name))
    assert not loads
    encoder.encode_documents(["自编资料"])
    encoder.encode_query("自编问题")
    assert len(loads) == 1
    assert calls[0][0] == ["自编资料"]
    assert calls[1][0] == [encoder.fingerprint["query_prompt"] + "自编问题"]
    assert all(kw["normalize_embeddings"] and kw["prompt"] == "" for _, kw in calls)
    with pytest.raises(RetrievalError, match="QUESTION_TOO_LONG"):
        encoder.encode_query("x" * 8193)
    assert len(calls) == 2


@pytest.mark.integration
def test_real_chroma_survives_two_fresh_processes_without_document_embedding(tmp_path):
    probe = Path(__file__).with_name("persistent_index_probe.py")
    # A dotenv in the working directory refuses Chroma before the SDK could read it.
    refusal = subprocess.run(
        [sys.executable, "-B", str(probe), "dotenv", str(tmp_path / "dotenv")],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=90,
    )
    assert refusal.returncode == 0, refusal.stderr
    assert json.loads(refusal.stdout) == dict(
        refused="CHROMA_CONFIGURATION_INVALID", build="INDEX_BUILD_FAILED"
    )
    results = []
    for mode in ("build", "open", "update"):
        completed = subprocess.run(
            [sys.executable, "-B", str(probe), mode, str(tmp_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=90,
        )
        assert completed.returncode == 0, completed.stderr
        results.append(json.loads(completed.stdout))
    first, second, updated = results
    assert first["dense_ids"] == second["dense_ids"] == second["keyword_ids"]
    assert first["corpus_id"] == second["corpus_id"]
    assert first["ref_sha256"] == second["ref_sha256"]
    assert first["document_calls"] == 1 and second["document_calls"] == 0
    assert not first["reused"] and second["reused"]
    assert updated["corpus_id"] != first["corpus_id"]
    assert updated["document_calls"] == 1
    assert updated["progress"][-1] == ["ready", 3, 3, 2]


def test_exact_search_ranks_every_stored_vector_without_the_collection_query(tmp_path, monkeypatch):
    """#78: exact mode keeps the vectors read for the seal and never asks HNSW."""
    pytest.importorskip("numpy")
    encoder = SyntheticEmbedding()
    texts = ("库存甲", "报销乙", "库存丙", "报销丁", "库存戊")
    repo = make_snapshot(tmp_path, encoder, texts)
    factory = FakeFactory()
    persistent.IndexStore(tmp_path, client_factory=factory).build(repo, encoder).close()
    approximate = persistent.IndexStore(tmp_path, client_factory=factory).open(repo, encoder)
    expected = approximate.search("库存", top_k=5)
    approximate.close()

    def refuse(self, **kwargs):
        raise AssertionError("exact search must not query the collection")

    monkeypatch.setattr(FakeCollection, "query", refuse)
    exact = persistent.IndexStore(tmp_path, client_factory=factory, exact=True).open(repo, encoder)
    hits = exact.search("库存", top_k=5)
    assert hits == expected
    # Equal distances keep the sorted chunk-ID order, so the result is reproducible.
    ids = [h.chunk_id for h in hits]
    library = {c["id"]: c["text"] for c in repo.chunks()}
    near = [i for i in ids if "库存" in library[i]]
    assert near == sorted(near) and ids[: len(near)] == near
    exact.close()


def test_exact_search_renormalizes_vectors_the_seal_check_accepts(tmp_path):
    """A squared norm of 1.0008 passes the seal check; the distance must still stay >= 0."""
    pytest.importorskip("numpy")

    class LooselyNormalized(SyntheticEmbedding):
        @staticmethod
        def vector(text):
            return [1.0004, 0.0, 0.0] if "库存" in text else [0.0, 1.0004, 0.0]

    encoder = LooselyNormalized()
    repo = make_snapshot(tmp_path, encoder, ("库存甲", "报销乙"))
    factory = FakeFactory()
    persistent.IndexStore(tmp_path, client_factory=factory).build(repo, encoder).close()
    exact = persistent.IndexStore(tmp_path, client_factory=factory, exact=True).open(repo, encoder)
    assert [round(h.score, 5) for h in exact.search("库存", top_k=2)] == [0.0, 1.0]
    exact.close()


def test_settings_choose_the_dense_search(tmp_path):
    from kb_agent.config import LocalSettings
    from kb_agent.retrieval.index_store import create_index_store

    # Exact by default since 11-01 (#78); approximate is the explicit choice.
    assert create_index_store(LocalSettings(data_dir=tmp_path))._exact is True
    approximate = create_index_store(LocalSettings(data_dir=tmp_path, dense_search="approximate"))
    assert approximate._exact is False
