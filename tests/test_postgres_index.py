"""PostgreSQL index and migration (#46); set KNOWTRACE_TEST_DATABASE_URL to run them."""

import importlib.util
import os
import sys
from pathlib import Path
from uuid import uuid4

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from test_persistent_index import SyntheticEmbedding, make_snapshot

from kb_agent.config import LocalSettings
from kb_agent.management import maintenance
from kb_agent.retrieval import persistent
from kb_agent.retrieval.interfaces import RetrievalError
from kb_agent.retrieval.keyword import KeywordIndex, build_keyword
from kb_agent.retrieval.pg_index import PgIndexStore, vector_text
from kb_agent.retrieval.service import RetrievalService
from kb_agent.storage import postgres
from kb_agent.storage.catalog import Catalog
from kb_agent.storage.database import StorageError, transaction

URL = os.environ.get("KNOWTRACE_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="no PostgreSQL configured")


@pytest.fixture
def bound(tmp_path, monkeypatch):
    monkeypatch.setenv("KNOWTRACE_DATABASE_URL", URL or "")
    schema = "kt_test_" + uuid4().hex[:20]
    data_dir = tmp_path / "home"
    binding = postgres.write_binding(data_dir, schema)
    yield data_dir
    connection = postgres.connect(binding)
    connection.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
    connection.close()


def store(data_dir):
    return PgIndexStore(data_dir, postgres.read_binding(data_dir))


def test_a_vector_reads_back_as_the_same_float32():
    assert vector_text([0.1, 1.0]) == "[0.1,1.0]"


def test_index_build_open_search_and_citation(bound):
    encoder = SyntheticEmbedding()
    repository = make_snapshot(bound, encoder)
    progress = []
    first = store(bound)
    first.progress = lambda *values: progress.append(values)
    with first.build(repository, encoder) as index:
        assert index.reused is False and index.corpus_id == repository.corpus_id
    assert progress[-1] == ("ready", 2, 2, 0)
    encoder.encode_documents = lambda *args: pytest.fail("Opening must not encode documents")
    with store(bound).open(repository, encoder) as index:
        assert index.reused is True
        chunks = list(reversed(repository.chunks()))
        assert index.stored_vectors([row["id"] for row in chunks]) == [
            encoder.vector(row["text"]) for row in chunks
        ]
        dense, keyword = index.search("库存", 1), index.keyword_search("AX-17", 1)
        assert dense[0].chunk_id == keyword[0].chunk_id
        assert dense[0].score == pytest.approx(0.0, abs=1e-6)
        assert dense[0].score_type == "cosine_distance" and keyword[0].score_type == "bm25"
        result = RetrievalService(repository, index).retrieve("库存", 1, strategy="dense")
        evidence = result.evidence[0]
        citation = result.citation(evidence.evidence_id, snapshot_id=result.snapshot_id)
        assert citation.supporting_quote == repository.get_chunk(evidence.chunk_id)["text"]


def test_open_before_a_build_says_so(bound):
    encoder = SyntheticEmbedding()
    repository = make_snapshot(bound, encoder)
    with pytest.raises(StorageError, match="INDEX_NOT_BUILT"):
        store(bound).open(repository, encoder)


def test_within_limits_both_searches_and_an_id_from_elsewhere_is_refused(bound):
    encoder = SyntheticEmbedding()
    repository = make_snapshot(bound, encoder)
    ids = [chunk["id"] for chunk in repository.chunks()]
    with store(bound).build(repository, encoder) as index:
        hit = next(h for h in index.search("库存", 2) if h.chunk_id != ids[0])
        only = frozenset({hit.chunk_id})
        assert [h.chunk_id for h in index.search("库存", 2, within=only)] == [hit.chunk_id]
        assert index.search("库存", 2, within=frozenset()) == ()
        with pytest.raises(RetrievalError, match="RETRIEVAL_INVALID"):
            index.search("库存", 2, within=frozenset({"other"}))
        with pytest.raises(RetrievalError, match="RETRIEVAL_INVALID"):
            index.keyword_search("库存", 2, within=frozenset({"other"}))


def test_equal_distances_keep_chunk_id_order_as_the_local_exact_search(bound):
    encoder = SyntheticEmbedding()
    repository = make_snapshot(bound, encoder, ("库存一", "库存二", "库存三"))
    expected = sorted(chunk["id"] for chunk in repository.chunks())
    with store(bound).build(repository, encoder) as index:
        assert [hit.chunk_id for hit in index.search("库存", 3)] == expected


def test_keyword_scores_are_the_same_numbers_as_the_local_index(bound, tmp_path):
    encoder = SyntheticEmbedding()
    repository = make_snapshot(bound, encoder, ("库存 AX-17 编号", "库存 数量 库存", "报销 流程"))
    chunks = repository.chunks()
    path = tmp_path / "keyword.sqlite3"
    build_keyword(path, chunks, "binding")
    local = KeywordIndex(path, binding="binding", chunk_ids=[c["id"] for c in chunks])
    try:
        with store(bound).build(repository, encoder) as index:
            for query in ("库存", "库存 编号", "报销流程 AX-17", "没有的词"):
                assert index.keyword_search(query, 3) == local.search(query, 3)
    finally:
        local.close()


def test_a_failed_build_keeps_the_published_generation_and_leaves_no_tables(bound):
    encoder = SyntheticEmbedding()
    repository = make_snapshot(bound, encoder)
    store(bound).build(repository, encoder).close()
    connection = postgres.connect(postgres.read_binding(bound))
    before = connection.table_names()

    def broken(_):
        raise ValueError

    encoder.encode_documents = broken
    with pytest.raises(StorageError, match="INDEX_EMBEDDING_FAILED"):
        store(bound).build(repository, encoder, rebuild=True, reuse=False)
    assert connection.table_names() == before
    connection.close()
    with store(bound).open(repository, encoder) as index:
        assert index.search("库存", 1)


def test_a_handle_on_the_replaced_generation_still_answers_and_older_ones_go(bound):
    encoder = SyntheticEmbedding()
    repository = make_snapshot(bound, encoder)
    first = store(bound).build(repository, encoder)
    store(bound).build(repository, encoder, rebuild=True).close()
    assert first.search("库存", 1) and first.keyword_search("库存", 1)
    first.close()
    for _ in range(3):
        store(bound).build(repository, encoder, rebuild=True).close()
    connection = postgres.connect(postgres.read_binding(bound))
    names = connection.table_names()
    connection.close()
    assert sum(name.startswith("vec_") for name in names) == 2


def test_a_read_transaction_sees_one_state(bound):
    with Catalog(bound, initialize=True) as first, Catalog(bound) as second:
        source = first.register_source(bound / "source")
        with first.read_transaction():
            count = first._connection.execute("SELECT count(*) FROM documents").fetchone()[0]
            second.register_document(source.source_id, "a.txt")
            again = first._connection.execute("SELECT count(*) FROM documents").fetchone()[0]
        assert (count, again) == (0, 0)
        assert first._connection.execute("SELECT count(*) FROM documents").fetchone()[0] == 1


def test_failed_deletions_of_two_versions_keep_the_live_generation(bound, monkeypatch):
    from test_import_pipeline import ImportEmbedding

    from kb_agent.ingestion.import_pipeline import ImportRunner
    from kb_agent.management.library import LibraryService

    settings, encoder = LocalSettings(data_dir=bound), ImportEmbedding()
    monkeypatch.setattr(maintenance, "create_embedding", lambda _: encoder)
    originals = bound / "originals"
    originals.mkdir()
    names = ["one.txt", "two.txt", "three.txt"]
    for name in names:
        (originals / name).write_text(f"Self-authored inventory {name}", encoding="utf-8")
    library = LibraryService(settings)
    library.initialize()
    try:
        with Catalog(bound) as catalog:
            runner = ImportRunner(catalog, settings, encoder)
            job = runner.jobs.create(originals, names, runner.spec)
            assert runner.run(job)["state"] == "succeeded"
            previous = catalog.snapshot()
            ids = {chunk["id"] for chunk in previous.chunks()}
            items = runner.jobs.items(job)
            remove = maintenance.remove_revision_content

            def fail_commit(catalog, revisions):
                remove(catalog, revisions)
                raise StorageError("STORAGE_FAILED")

            with monkeypatch.context() as patch:
                patch.setattr(maintenance, "remove_revision_content", fail_commit)
                for item in items[:2]:

                    def resolve(_, item=item):
                        return {(item["doc_id"], item["target_revision"])}, set()

                    with pytest.raises(StorageError, match="STORAGE_FAILED"):
                        library.remove_import_revisions(resolve)
                    snapshot = catalog.snapshot()
                    assert snapshot.corpus_id == previous.corpus_id
                    with store(bound).open(snapshot, encoder) as index:
                        assert {hit.chunk_id for hit in index.search("inventory", 3)} == ids
                        assert {hit.chunk_id for hit in index.keyword_search("inventory", 3)} == ids
            library.remove_import_revisions(resolve)
            assert len(catalog.corpus_descriptor()["documents"]) == 2
    finally:
        library.close()


def test_a_conflict_rolls_the_transaction_back_as_on_sqlite(bound):
    with Catalog(bound, initialize=True) as catalog:
        connection = catalog._connection
        source = catalog.register_source(bound / "source")
        with pytest.raises(StorageError, match="STORAGE_CONFLICT"):
            with transaction(connection):
                row = (source.source_id, "E:/other", "other-key")
                connection.execute("INSERT INTO sources VALUES (?, ?, ?, 'local')", row)
        assert not connection.in_transaction
        assert connection.execute("SELECT count(*) FROM sources").fetchone()[0] == 1


def test_migration_keeps_identity_seals_and_results(tmp_path, monkeypatch):
    pytest.importorskip("chromadb")
    spec = importlib.util.spec_from_file_location(
        "migrate_to_postgres", ROOT / "scripts/migrate_to_postgres.py"
    )
    migrate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migrate)
    monkeypatch.setenv("KNOWTRACE_DATABASE_URL", URL or "")
    local, target = tmp_path / "local", tmp_path / "target"
    encoder = SyntheticEmbedding()
    repository = make_snapshot(local, encoder)
    with persistent.IndexStore(local).build(repository, encoder) as index:
        expected = index.keyword_search("AX-17", 2)
    schema = "kt_test_" + uuid4().hex[:20]
    argv = ["migrate", "--source", str(local), "--target", str(target), "--schema", schema]
    monkeypatch.setattr(sys, "argv", argv)
    try:
        assert migrate.main() == 0
        with Catalog(target) as catalog:
            moved = catalog.snapshot()
        assert moved.corpus_id == repository.corpus_id
        encoder.encode_documents = lambda *args: pytest.fail("Migration must not embed")
        with store(target).open(moved, encoder) as index:
            assert index.keyword_search("AX-17", 2) == expected
            assert index.search("库存", 1)[0].chunk_id == expected[0].chunk_id
    finally:
        connection = postgres.connect(postgres.read_binding(target))
        connection.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
        connection.close()
