"""Contract and provenance checks with synthetic text; BGE runs in a child process."""

import hashlib
import json
import os
import subprocess
import sys
import unittest
from copy import deepcopy
from dataclasses import FrozenInstanceError, asdict
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.grounding.grounded_answer import (
    build_payload,
    catalog_digest,
    make_catalog,
    resolve_answer,
)
from kb_agent.retrieval.hybrid_retrieval import retrieve_hybrid
from kb_agent.retrieval.interfaces import RetrievalError, SearchHit
from kb_agent.retrieval.service import (
    LocalIndexAdapter,
    RetrievalService,
    build_memory_retriever,
)
from kb_agent.storage.memory import MemoryRepository


def record(source="a", text="虚构补标方案：身份经人工确认后，才能补标。", **extra):
    return dict(source_id=source, source="虚构补标方案", location="第1段", text=text, **extra)


def chunk(row, *, text=None, ordinal=1):
    text = row["text"] if text is None else text
    metadata = {k: deepcopy(v) for k, v in row.items() if k not in {"text", "context_prefix"}}
    metadata["chunk"] = ordinal
    key = f"{row['source_id']}\0{row['location']}\0{ordinal}\0{text}"
    return dict(id=hashlib.sha256(key.encode()).hexdigest(), text=text, metadata=metadata)


class DenseFixture:
    def __init__(self, chunks):
        self.chunks = deepcopy(chunks)
        self.calls = []
        self.closed = 0

    def search(self, query, top_k):
        self.calls.append((query, top_k))
        return [
            dict(text=c["text"], metadata=deepcopy(c["metadata"]), distance=i / 10)
            for i, c in enumerate(self.chunks[:top_k])
        ]

    def close(self):
        self.closed += 1


def fixture(rows=None, chunks=None):
    rows = [record()] if rows is None else rows
    chunks = [chunk(r) for r in rows] if chunks is None else chunks
    repository = MemoryRepository(rows, chunks)
    backend = DenseFixture(chunks)
    adapter = LocalIndexAdapter(backend, repository)
    return repository, backend, adapter, RetrievalService(repository, adapter)


class RepositoryTests(unittest.TestCase):
    def test_inputs_and_reads_are_detached_including_nested_metadata(self):
        rows = [record(extra={"synthetic": ["original"]})]
        chunks = [chunk(rows[0])]
        repository = MemoryRepository(rows, chunks)
        rows[0]["text"] = "changed"
        chunks[0]["metadata"]["extra"]["synthetic"].append("changed")
        returned = repository.records()
        returned[0]["extra"]["synthetic"].append("changed")
        got = repository.get_chunk(chunks[0]["id"])
        got["metadata"]["extra"].clear()
        self.assertEqual(repository.records()[0]["extra"], {"synthetic": ["original"]})
        self.assertNotEqual(repository.records()[0]["text"], "changed")
        self.assertEqual(repository.chunks()[0]["metadata"]["extra"], {"synthetic": ["original"]})

    def test_invalid_records_and_duplicate_positions_are_rejected(self):
        for rows in (
            [record(), record()],
            [record(text=" ")],
            [record(context_prefix="wrong")],
            [record(page=True)],
            [record(source_type="unknown")],
            [record(url="https://example.invalid")],
            [record(source_type="web", url="https://example.invalid", fetched_at="2026-09-27")],
            [record(source_type="web", url="file:///synthetic", fetched_at="2026-09-27T00:00:00Z")],
        ):
            with self.subTest(rows=rows), self.assertRaises(RetrievalError) as caught:
                MemoryRepository(rows, [])
            self.assertEqual(caught.exception.code, "REPOSITORY_INVALID")
            self.assertNotIn("虚构", str(caught.exception))

    def test_chunk_identity_metadata_and_body_must_match_repository(self):
        row = record()
        original = chunk(row)
        for broken in (
            dict(original, text="invented"),
            dict(original, metadata={**original["metadata"], "page": 99}),
            dict(original, metadata={**original["metadata"], "source_id": "unknown"}),
            dict(original, metadata={**original["metadata"], "chunk": True}),
        ):
            with self.assertRaises(RetrievalError):
                MemoryRepository([row], [broken])
        for chunks in ([], [original, original], [original, dict(original, id="other")]):
            with self.assertRaises(RetrievalError):
                MemoryRepository([row], chunks)

    def test_repeated_table_header_with_later_body_is_valid(self):
        row = record(text="表头\n前半行；后半行", context_prefix="表头\n")
        part = chunk(row, text="表头\n后半行")
        self.assertNotIn(part["text"], row["text"])
        repository = MemoryRepository([row], [part])
        self.assertEqual(repository.get_chunk(part["id"]), part)

    def test_unknown_ids_are_controlled_and_no_paths_are_opened(self):
        row = record(source_path="must-not-be-opened")
        with patch("builtins.open", side_effect=AssertionError("file read")):
            repository = MemoryRepository([row], [chunk(row)])
            self.assertEqual(repository.get_record("a", "第1段"), row)
        for operation in (
            lambda: repository.get_record("unknown", "第1段"),
            lambda: repository.get_chunk("unknown"),
        ):
            with self.assertRaises(RetrievalError):
                operation()


class RetrievalServiceTests(unittest.TestCase):
    def test_full_legacy_result_query_order_and_catalog_are_unchanged(self):
        rows = [
            record("a"),
            record("b", text="虚构补标方案：身份经人工确认后，\n才能补标。"),
            record("c", text="虚构补标方案：身份未经人工确认，不允许补标。"),
        ]
        repository, backend, adapter, service = fixture(rows)
        question = "补标方案是什么？适用条件是什么？"
        expected = retrieve_hybrid(backend, rows, question, 5)
        previous_calls = list(backend.calls)
        backend.calls.clear()
        result = service.retrieve(question, 5)
        self.assertEqual(result.legacy_result(), expected)
        self.assertEqual(backend.calls, previous_calls)
        expected_catalog = make_catalog(expected["results"])
        self.assertEqual(result.catalog(), expected_catalog)
        self.assertEqual(catalog_digest(result.catalog()), catalog_digest(expected_catalog))
        self.assertTrue(any(len(e.equivalent_sources) == 2 for e in result.evidence))
        self.assertEqual(repository.records(), rows)
        adapter.close()

    def test_untrusted_backend_metadata_is_replaced_with_canonical_source(self):
        row = record(page=2, source_path="synthetic-private-path")
        repository, backend, adapter, service = fixture([row])
        backend.chunks[0]["metadata"].update(
            page=99, source="forged", url="https://example.invalid"
        )
        result = service.retrieve("补标方案")
        item = result.evidence[0]
        self.assertEqual(item.source.page, 2)
        self.assertEqual(item.source.source, row["source"])
        self.assertIsNone(item.source.url)
        self.assertNotIn("source_path", asdict(item.source))
        self.assertEqual(result.catalog()[0]["metadata"], repository.chunks()[0]["metadata"])

    def test_unknown_or_forged_dense_results_are_rejected(self):
        for kind in ("text", "id", "distance", "duplicate"):
            repository, backend, adapter, service = fixture()
            returned = backend.search("synthetic", 3)
            if kind == "text":
                returned[0]["text"] = "invented"
            elif kind == "id":
                returned[0]["metadata"]["source_id"] = "unknown"
            elif kind == "distance":
                returned[0]["distance"] = float("nan")
            else:
                returned.append(deepcopy(returned[0]))
            with (
                patch.object(backend, "search", return_value=returned),
                self.assertRaises(RetrievalError),
            ):
                service.retrieve("补标方案")
        repository, _, _, _ = fixture()
        index = MagicMock()
        index.search.return_value = (SearchHit("unknown", 0.1),)
        with self.assertRaises(RetrievalError):
            RetrievalService(repository, index).retrieve("补标方案")

    def test_public_evidence_and_catalog_remain_frozen_and_request_scoped(self):
        _, _, _, service = fixture()
        first = service.retrieve("补标方案")
        second = service.retrieve("适用条件")
        exported = first.catalog()
        original = first.catalog()
        exported[0]["text"] = "changed"
        first.legacy_result()["results"].clear()
        self.assertEqual(first.catalog(), original)
        with self.assertRaises(FrozenInstanceError):
            first.evidence[0].source.location = "changed"
        with self.assertRaises(RetrievalError):
            first.citation(first.evidence[0].evidence_id, snapshot_id=second.snapshot_id)
        with self.assertRaises(RetrievalError):
            first.citation("E999.S1", snapshot_id=first.snapshot_id)
        citation = first.citation(first.evidence[0].evidence_id, snapshot_id=first.snapshot_id)
        service.close()
        self.assertEqual(citation.supporting_quote, original[0]["text"])
        self.assertEqual(citation.semantic_review, "pending")
        self.assertEqual(citation.quote_origin, "program_resolved_from_retrieval_snapshot")

    def test_dense_questions_copy_the_corpus_once_per_service(self):
        # #75: the repository deep-copies on every call; one read-only copy now serves every
        # dense question of the service, and what a question returns is still its own.
        repository, _, _, service = fixture()
        with (
            patch.object(repository, "records", wraps=repository.records) as records,
            patch.object(repository, "chunks", wraps=repository.chunks) as chunks,
        ):
            first = service.retrieve("补标方案", strategy="dense")
            exported = first.catalog()
            exported[0]["text"] = "changed"
            first.legacy_result()["results"][0]["metadata"]["page"] = 99
            again = [service.retrieve("补标方案", strategy="dense") for _ in range(2)]
        self.assertEqual((records.call_count, chunks.call_count), (1, 1))
        self.assertEqual([result.catalog() for result in again], [first.catalog()] * 2)
        self.assertEqual(again[0].legacy_result()["results"], first.legacy_result()["results"])
        service.close()
        with self.assertRaises(RetrievalError):
            service.retrieve("补标方案", strategy="dense")

    def test_short_position_expansion_and_long_chunk_offsets_keep_their_basis(self):
        short = record(text="表头\n前半行；后半行", context_prefix="表头\n")
        long = record("b", text="表头\n" + "前文；" * 600 + "后半行", context_prefix="表头\n")
        parts = [chunk(short, text="表头\n后半行"), chunk(long, text="表头\n后半行")]
        _, _, _, service = fixture([short, long], parts)
        result = service.retrieve("后半行")
        parents = {f"E{i}": h for i, h in enumerate(result.legacy_result()["results"], 1)}
        self.assertEqual({e.scope for e in result.evidence}, {"source_record", "chunk"})
        for item in result.evidence:
            text = parents[item.parent_evidence_id]["text"]
            self.assertEqual(item.text, text[item.start : item.end])
            self.assertEqual(item.parent_text_sha256, hashlib.sha256(text.encode()).hexdigest())
        long_evidence = next(e for e in result.evidence if e.scope == "chunk")
        self.assertEqual(long_evidence.text, parts[1]["text"])
        self.assertNotIn(long_evidence.text, long["text"])

        # A repeated header plus a later long body spans multiple catalog entries.
        long_part = chunk(long, text="表头\n" + "前文；" * 400 + "后半行")
        _, _, _, segmented = fixture([long], [long_part])
        snapshot = segmented.retrieve("后半行")
        later = next(e for e in snapshot.evidence if e.start > 0)
        self.assertEqual(later.evidence_id, "E1.S2")
        citation = snapshot.citation(later.evidence_id, snapshot_id=snapshot.snapshot_id)
        self.assertEqual(citation.supporting_quote, long_part["text"][later.start : later.end])

    def test_catalog_feeds_existing_grounding_without_changing_prompt_or_digest(self):
        _, _, _, service = fixture()
        result = service.retrieve("补标方案")
        catalog = result.catalog()
        request = build_payload("补标方案", catalog, "synthetic-model")
        response = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": json.dumps(
                            {
                                "status": "supported",
                                "claims": [
                                    {
                                        "text": "虚构结论",
                                        "kind": "fact",
                                        "evidence_ids": [catalog[0]["id"]],
                                    }
                                ],
                                "missing_info": [],
                            }
                        )
                    },
                }
            ]
        }
        answer = resolve_answer(response, result.catalog(), request)
        self.assertEqual(answer["semantic_review"], "pending")
        self.assertEqual(
            answer["claims"][0]["citations"][0]["supporting_quote"], result.evidence[0].text
        )

    def test_empty_corpus_returns_no_evidence_and_never_searches(self):
        index = MagicMock()
        service = RetrievalService(MemoryRepository([], []), index)
        result = service.retrieve("自编问题")
        self.assertEqual(result.evidence, ())
        self.assertEqual(result.catalog(), [])
        index.search.assert_not_called()

    def test_invalid_inputs_closed_state_and_ownership(self):
        repository, backend, adapter, service = fixture()
        for question, top_k in ((" ", 5), (None, 5), ("问题", True), ("问题", 0), ("问题", 21)):
            with self.assertRaises(RetrievalError):
                service.retrieve(question, top_k)
        self.assertEqual(backend.calls, [])
        service.close()
        service.close()
        self.assertEqual(backend.closed, 0)
        with self.assertRaises(RetrievalError):
            service.retrieve("问题")
        with RetrievalService(repository, adapter, owns_index=True) as owned:
            owned.retrieve("补标方案")
        owned.close()
        self.assertEqual(backend.closed, 1)
        with self.assertRaises(RetrievalError):
            adapter.search("问题", 5)

    def test_web_provenance_is_reserved_data_only(self):
        row = record(
            source_type="web",
            url="https://example.invalid/synthetic",
            fetched_at="2026-09-27T00:00:00Z",
        )
        with patch("socket.create_connection", side_effect=AssertionError("network")):
            _, _, _, service = fixture([row])
            source = service.retrieve("补标方案").evidence[0].source
        self.assertEqual(source.source_type, "web")
        self.assertEqual(source.url, row["url"])
        self.assertEqual(source.fetched_at, row["fetched_at"])

    def test_failed_close_blocks_queries_but_allows_cleanup_retry(self):
        repository, backend, adapter, _ = fixture()
        service = RetrievalService(repository, adapter, owns_index=True)
        with patch.object(
            backend, "close", side_effect=[OSError("synthetic-private"), None]
        ) as close:
            with self.assertRaises(RetrievalError) as caught:
                service.close()
            self.assertNotIn("synthetic-private", str(caught.exception))
            with self.assertRaises(RetrievalError):
                service.retrieve("问题")
            with self.assertRaises(RetrievalError):
                adapter.search("问题", 1)
            service.close()
            service.close()
            self.assertEqual(close.call_count, 2)

    def test_index_initialization_failure_deletes_created_collection(self):
        from types import SimpleNamespace

        from kb_agent.retrieval import local_demo

        model = MagicMock()
        model.encode.side_effect = RuntimeError("synthetic-encode-failure")
        client = MagicMock()
        client.create_collection.return_value.name = "synthetic-collection"
        with (
            patch.object(local_demo, "load_embedding", return_value=model),
            patch.object(local_demo, "make_chunks", return_value=[chunk(record())]),
            patch.dict(
                sys.modules,
                {
                    "chromadb": SimpleNamespace(EphemeralClient=lambda *_: client),
                    "chromadb.config": SimpleNamespace(Settings=lambda **_: None),
                },
            ),
            self.assertRaises(RuntimeError),
        ):
            local_demo.LocalIndex([record()])
        client.delete_collection.assert_called_once_with("synthetic-collection")

    def test_import_and_memory_construction_have_no_model_network_or_source_reads(self):
        script = r"""
import importlib.abc, os, sys
from pathlib import Path
class NoModels(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'chromadb', 'sentence_transformers'}:
            raise AssertionError('model import')
def guard(event, args):
    if event in {'socket.connect', 'socket.getaddrinfo', 'socket.sendto'}:
        raise AssertionError('network')
    if event == 'open' and isinstance(args[0], (str, bytes)):
        name = Path(os.fsdecode(args[0])).name
        if name.startswith('.env') or name == 'synthetic-source-must-not-open':
            raise AssertionError('source or credential read')
sys.addaudithook(guard)
def no_hook(*args): raise AssertionError('process offline hook')
sys.addaudithook = no_hook
sys.meta_path.insert(0, NoModels())
sys.path.insert(0, sys.argv[1])
from kb_agent.storage.memory import MemoryRepository
from kb_agent.retrieval.service import RetrievalService, build_memory_retriever
row = dict(source_id='a', location='one', text='synthetic-body', source_path='synthetic-source-must-not-open')
repo = MemoryRepository([row], [dict(id='c', text=row['text'], metadata={k:v for k,v in row.items() if k != 'text'} | dict(chunk=1))])
class Index:
    def search(self, query, top_k): return ()
    def close(self): pass
assert RetrievalService(repo, Index()).retrieve('synthetic').catalog()
assert not build_memory_retriever([]).retrieve('synthetic').evidence
print('isolated memory contracts passed')
"""
        result = subprocess.run(
            [sys.executable, "-B", "-c", script, str(Path(__file__).resolve().parents[1] / "src")],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "isolated memory contracts passed")

    def test_factory_validates_before_model_and_releases_backend_on_binding_failure(self):
        with patch("kb_agent.retrieval.local_demo.LocalIndex") as constructor:
            with self.assertRaises(RetrievalError):
                build_memory_retriever([record(), record()])
            constructor.assert_not_called()
            with build_memory_retriever([]) as service:
                self.assertEqual(service.retrieve("问题").evidence, ())
            constructor.assert_not_called()
            constructor.return_value.chunks = []
            with self.assertRaises(RetrievalError):
                build_memory_retriever([record()])
            constructor.return_value.close.assert_called_once()


INTEGRATION_PROBE = r"""
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from kb_agent.observability.anonymous_log import run_isolated_cli

def main(*, diagnostic_stream=None, protocol_stream=None):
    from kb_agent.retrieval.local_demo import LocalIndex, sample_records
    from kb_agent.retrieval.hybrid_retrieval import retrieve_hybrid
    from kb_agent.grounding.grounded_answer import make_catalog, catalog_digest
    from kb_agent.storage.memory import MemoryRepository
    from kb_agent.retrieval.service import LocalIndexAdapter, RetrievalService
    rows = sample_records()
    questions = json.loads((Path(sys.argv[1]).parent / 'eval/retrieval_synthetic.json').read_text(encoding='utf-8'))
    backend = LocalIndex(rows)
    try:
        repository = MemoryRepository(rows, backend.chunks)
        adapter = LocalIndexAdapter(backend, repository)
        service = RetrievalService(repository, adapter)
        ranks, dense_ranks, cases = [], [], []
        for q in questions:
            dense = backend.search(q['query'], 5)
            converted = []
            for hit in adapter.search(q['query'], 5):
                c = repository.get_chunk(hit.chunk_id)
                converted.append(dict(text=c['text'], metadata=c['metadata'], distance=hit.score))
            assert dense == converted
            expected = retrieve_hybrid(backend, rows, q['query'], 5)
            actual = service.retrieve(q['query'], 5)
            assert actual.legacy_result() == expected
            assert actual.catalog() == make_catalog(expected['results'])
            assert catalog_digest(actual.catalog()) == catalog_digest(make_catalog(expected['results']))
            if q['expected_source_ids']:
                rank = next((i for i,h in enumerate(actual.legacy_result()['results'],1) if h['metadata']['source_id'] in q['expected_source_ids']), None)
                dense_rank = next((i for i,h in enumerate(dense,1) if h['metadata']['source_id'] in q['expected_source_ids']), None)
                ranks.append(rank)
                dense_ranks.append(dense_rank)
                cases.append(dict(id=q['id'], dense_rank=dense_rank, hybrid_rank=rank))
        assert repository.records() == rows
        def metrics(values):
            return dict(hit_at_1=sum(r == 1 for r in values)/len(values), hit_at_5=sum(r is not None for r in values)/len(values), mrr_at_5=sum(1/r for r in values if r)/len(values))
        print(json.dumps(dict(cases=len(questions), scored=len(ranks), chunks=len(backend.chunks), dense_equal=True, hybrid_equal=True, catalog_equal=True, dense=metrics(dense_ranks), hybrid=metrics(ranks), ranked_cases=cases)), file=protocol_stream)
    finally:
        backend.close()
    return 0

raise SystemExit(run_isolated_cli(main, 'demo'))
"""


@pytest.mark.integration
class RetrievalServiceIntegrationTests(unittest.TestCase):
    def test_frozen_twenty_questions_match_existing_dense_hybrid_and_catalog(self):
        src = Path(__file__).resolve().parents[1] / "src"
        env = {
            k: os.environ[k]
            for k in ("PATH", "SYSTEMROOT", "USERPROFILE", "TEMP", "TMP")
            if k in os.environ
        }
        env["PYTHONUTF8"] = "1"
        result = subprocess.run(
            [sys.executable, "-B", "-c", INTEGRATION_PROBE, str(src)],
            cwd=src.parent,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=180,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["cases"], 20)
        self.assertEqual(report["scored"], 18)
        self.assertTrue(
            report["dense_equal"] and report["hybrid_equal"] and report["catalog_equal"]
        )
        print("M1 synthetic adapter comparison: " + json.dumps(report))


if __name__ == "__main__":
    unittest.main()
