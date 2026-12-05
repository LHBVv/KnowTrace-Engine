"""Explicit self-authored files; no business data or real models."""

import hashlib
import io
import json
import os
import sqlite3
import subprocess
import sys
import threading
from pathlib import Path
from zipfile import ZipFile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cli_helpers import python_module
from test_persistent_index import FakeFactory, SyntheticEmbedding

import kb_agent.ingestion.parse_source as parsing
from kb_agent.config import LocalSettings
from kb_agent.ingestion import import_source
from kb_agent.ingestion.import_pipeline import ImportCancelled, ImportRunner, pipeline_spec
from kb_agent.ingestion.import_source import ImportFailure, format_gate
from kb_agent.ingestion.parse_source import parse_source
from kb_agent.retrieval.persistent import IndexStore
from kb_agent.storage import database
from kb_agent.storage.catalog import Catalog
from kb_agent.storage.database import StorageError, transaction


class ImportEmbedding(SyntheticEmbedding):
    def __init__(self):
        super().__init__()
        self.chunk_calls = 0

    def chunk_records(self, records):
        self.chunk_calls += 1
        return [
            dict(
                id=f"piece-{i}",
                text=row["text"],
                metadata={
                    **{k: v for k, v in row.items() if k not in {"text", "context_prefix"}},
                    "chunk": 1,
                },
            )
            for i, row in enumerate(records)
        ]


@pytest.fixture
def context(tmp_path):
    source = tmp_path / "self-authored"
    source.mkdir()
    settings = LocalSettings(data_dir=tmp_path / "home")
    encoder = ImportEmbedding()
    factory = FakeFactory()
    with Catalog(settings.data_dir, initialize=True) as catalog:
        runner = ImportRunner(
            catalog,
            settings,
            encoder,
            indexes=IndexStore(settings.data_dir, client_factory=factory),
        )
        yield catalog, runner, source


def enqueue(context, names=("synthetic.txt",)):
    catalog, runner, source = context
    for name in names:
        (source / name).write_text("库存 AX-17 自编内容。", encoding="utf-8")
    return runner.jobs.create(source, list(names), runner.spec)


def test_parent_selection_reuses_existing_child_and_ambiguous_identity_rolls_back(context):
    catalog, runner, source = context
    child = source / "nested"
    first = runner.jobs.create(child, ["same.txt"], runner.spec)
    original = runner.jobs.items(first)[0]
    second = runner.jobs.create(source, ["nested/same.txt"], runner.spec)
    reused = runner.jobs.items(second)[0]
    assert all(
        reused[k] == original[k] for k in ("doc_id", "source_id", "root_path", "relative_path")
    )
    # Simulate pre-existing legacy overlap without auto-merging either identity.
    parent = catalog.register_source(source)
    catalog.register_document(parent.source_id, "nested/same.txt")
    before = catalog._connection.execute("SELECT count(*) FROM import_jobs").fetchone()[0]
    with pytest.raises(StorageError, match="IMPORT_DOCUMENT_AMBIGUOUS"):
        runner.jobs.create(source, ["nested/same.txt"], runner.spec)
    assert catalog._connection.execute("SELECT count(*) FROM import_jobs").fetchone()[0] == before


def test_parser_uses_bounded_exact_byte_copy_without_a_process(context, monkeypatch):
    _, runner, source = context
    path = source / "synthetic.txt"
    body = "Self-authored parser fixture"
    path.write_text(body, encoding="utf-8")
    original = parsing.load_file
    copies = []

    def inspect(copy, *, settings, page_check):
        assert copy != path and copy.read_text(encoding="utf-8") == body
        assert settings is runner.settings
        assert settings.max_file_bytes == runner.settings.max_file_bytes
        copies.append(copy)
        return original(copy, settings=settings, page_check=page_check)

    monkeypatch.setattr(parsing, "load_file", inspect)
    monkeypatch.setattr(
        subprocess, "Popen", lambda *a, **k: pytest.fail("parser spawned a process")
    )
    result = parse_source(path, settings=runner.settings, reuse_digest=None)
    assert result["digest"] == hashlib.sha256(body.encode()).hexdigest()
    assert result["records"] and len(copies) == 1 and not copies[0].exists()


def test_real_parser_import_duplicate_and_updated_file(context):
    catalog, runner, source = context
    job = enqueue(context)
    status = runner.run(job)
    assert status["state"] == "succeeded" and status["counts"]["succeeded"] == 1
    assert runner.embedder.chunk_calls == runner.embedder.document_calls == 1
    assert str(source) not in json.dumps(status) and "synthetic.txt" not in json.dumps(status)
    item = runner.jobs.items(job)[0]
    assert catalog.document(item["doc_id"]).current_revision == 1
    assert (
        catalog.versions(item["doc_id"])[0].content_sha256
        == hashlib.sha256((source / "synthetic.txt").read_bytes()).hexdigest()
    )
    assert catalog.snapshot().records()[0]["source_path"] == str(source / "synthetic.txt")
    assert not list((runner.settings.data_dir / "storage/import-staging").iterdir())
    again = runner.jobs.create(source, ["synthetic.txt"], runner.spec)
    assert runner.run(again)["state"] == "succeeded"
    assert runner.embedder.chunk_calls == runner.embedder.document_calls == 1
    assert catalog.document(item["doc_id"]).current_revision == 1
    (source / "synthetic.txt").write_text("库存 AX-17 自编更新版。", encoding="utf-8")
    updated = runner.jobs.create(source, ["synthetic.txt"], runner.spec)
    assert runner.run(updated)["state"] == "succeeded"
    assert catalog.document(item["doc_id"]).current_revision == 2
    assert "更新版" in catalog.snapshot().records()[0]["text"]


def test_pptx_parser_upgrade_republishes_extra_locations_and_reuses_only_the_new_version(
    context, monkeypatch
):
    from pptx import Presentation
    from pptx.chart.data import CategoryChartData
    from pptx.enum.chart import XL_CHART_TYPE
    from pptx.util import Inches

    from kb_agent.ingestion import import_pipeline

    catalog, original_runner, source = context
    path = source / "synthetic-presentation.pptx"
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    slide.shapes.add_textbox(0, 0, Inches(4), Inches(1)).text = "自编业绩说明"
    data = CategoryChartData()
    data.categories = ["第一期", "第二期"]
    data.add_series("自编收入", [12.5, 17.25])
    slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, 0, 0, Inches(4), Inches(3), data)
    slide.notes_slide.notes_text_frame.text = "自编备注：统计范围包括两个事业部。"
    presentation.save(path)

    current_version = import_pipeline.PARSER_VERSION
    previous_version = "load-documents-v1:xlsx-default-headers-v1"
    assert current_version != previous_version
    monkeypatch.setattr(import_pipeline, "PARSER_VERSION", previous_version)

    def old_parser(*args, **kwargs):
        parsed = parse_source(*args, **kwargs)
        if parsed["records"] is not None:
            parsed["records"] = [
                record for record in parsed["records"] if record["location"] == "第 1 页"
            ]
        return parsed

    previous = ImportRunner(
        catalog,
        original_runner.settings,
        original_runner.embedder,
        parser=old_parser,
        indexes=original_runner.indexes,
    )
    job = previous.jobs.create(source, [path.name], previous.spec)
    assert previous.run(job)["state"] == "succeeded"
    identity = previous.jobs.items(job)[0]["doc_id"]
    assert len(catalog.snapshot().records()) == 1

    monkeypatch.setattr(import_pipeline, "PARSER_VERSION", current_version)
    reuse_digests = []

    def current_parser(*args, **kwargs):
        if not kwargs.get("verify_only"):
            reuse_digests.append(kwargs["reuse_digest"])
        return parse_source(*args, **kwargs)

    current = ImportRunner(
        catalog,
        original_runner.settings,
        original_runner.embedder,
        parser=current_parser,
        indexes=original_runner.indexes,
    )
    job = current.jobs.create(source, [path.name], current.spec)
    assert current.run(job)["state"] == "succeeded"
    assert reuse_digests == [None]
    assert catalog.document(identity).current_revision == 2
    records = catalog.snapshot().records()
    assert len(records) == 3
    assert len({record["location"] for record in records}) == 3
    assert all(record["page"] == 1 and record["source_path"] == str(path) for record in records)
    assert any("图表" in row["location"] and "17.25" in row["text"] for row in records)
    assert any("备注" in row["location"] and "两个事业部" in row["text"] for row in records)
    assert all(row["parser_version"] == current_version for row in records)

    calls = current.embedder.chunk_calls
    monkeypatch.setattr(
        parsing, "load_file", lambda *a, **k: pytest.fail("unchanged new version was reparsed")
    )
    repeated = current.jobs.create(source, [path.name], current.spec)
    assert current.run(repeated)["state"] == "succeeded"
    assert reuse_digests[-1] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert catalog.document(identity).current_revision == 2
    assert current.embedder.chunk_calls == calls


def test_invalid_pptx_relationship_is_a_permanent_parse_failure():
    from kb_agent.ingestion.load_documents import DocumentLoadError

    failure = import_source.classify_parse(
        DocumentLoadError("PPTX structure is invalid", code="pptx_structure_error")
    )
    assert (failure.code, failure.state) == ("IMPORT_PARSE_INVALID", "permanent_failed")


def test_pdf_table_upgrade_persists_cells_and_reuses_only_the_new_parser_version(
    context, monkeypatch
):
    from pdf_table_fixtures import financial_table, write_pdf

    from kb_agent.ingestion import import_pipeline
    from kb_agent.retrieval.local_demo import make_chunks

    catalog, baseline, source = context
    path = write_pdf(source / "synthetic-table.pdf", [financial_table()])
    current_version = import_pipeline.PARSER_VERSION
    old_version = "load-documents-v1:xlsx-default-headers-v1"
    assert current_version != old_version
    monkeypatch.setattr(import_pipeline, "PARSER_VERSION", old_version)

    def old_parser(*args, **kwargs):
        parsed = parse_source(*args, **kwargs)
        if parsed["records"] is not None:
            parsed["records"] = [row for row in parsed["records"] if "pdf_table_id" not in row]
        return parsed

    old = ImportRunner(
        catalog, baseline.settings, baseline.embedder, parser=old_parser, indexes=baseline.indexes
    )
    old_job = old.jobs.create(source, [path.name], old.spec)
    assert old.run(old_job)["state"] == "succeeded"
    identity = old.jobs.items(old_job)[0]["doc_id"]
    assert len(catalog.snapshot().records()) == 1
    monkeypatch.setattr(import_pipeline, "PARSER_VERSION", current_version)
    reuse = []

    def current_parser(*args, **kwargs):
        if not kwargs.get("verify_only"):
            reuse.append(kwargs["reuse_digest"])
        return parse_source(*args, **kwargs)

    current = ImportRunner(
        catalog,
        baseline.settings,
        baseline.embedder,
        parser=current_parser,
        indexes=baseline.indexes,
    )
    job = current.jobs.create(source, [path.name], current.spec)
    assert current.run(job)["state"] == "succeeded"
    assert reuse == [None]
    assert catalog.document(identity).current_revision == 2
    records = catalog.snapshot().records()
    structured = [row for row in records if "pdf_table_id" in row]
    assert len(structured) == 4
    assert len({row["position_id"] for row in records}) == 5
    for row in structured:
        assert row["source_path"] == str(path) and row["page"] == 1
        assert row["parser_version"] == current_version
        details = json.loads(row["pdf_table_context"])
        assert details["header_rows"] == [1, 2]
        assert details["unit"]["value"] == "万元"
    values = [json.loads(row["pdf_table_cells"]) for row in structured]
    assert any(cell["text"] == "1,234.00" for cells in values for cell in cells)

    class SyntheticTokenizer:
        def encode(self, text, **_):
            return list(text)

    chunks = make_chunks(structured, SyntheticTokenizer(), 8192)
    assert chunks
    for chunk in chunks:
        assert "表 1" in chunk["metadata"]["location"]
        assert all(type(value) in {str, int, float, bool} for value in chunk["metadata"].values())
        assert json.loads(chunk["metadata"]["pdf_table_cells"])
        assert chunk["text"].startswith(structured[0]["context_prefix"])

    calls = current.embedder.chunk_calls
    monkeypatch.setattr(parsing, "load_file", lambda *a, **k: pytest.fail("new parser repeated"))
    again = current.jobs.create(source, [path.name], current.spec)
    assert current.run(again)["state"] == "succeeded"
    assert reuse[-1] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert current.embedder.chunk_calls == calls
    assert catalog.document(identity).current_revision == 2


def test_failed_pdf_can_be_imported_by_new_job_without_a_global_parser_version_bump(
    context, monkeypatch
):
    from pdf_table_fixtures import financial_table, write_pdf

    from kb_agent.ingestion import pdf_documents
    from kb_agent.ingestion.load_documents import DocumentLoadError

    catalog, runner, source = context
    path = write_pdf(source / "synthetic-retry-table.pdf", [financial_table()] * 2)
    current_loader = parsing.load_file

    def previous_failure(*args, **kwargs):
        raise DocumentLoadError("Synthetic table error", code="pdf_structure_error")

    monkeypatch.setattr(parsing, "load_file", previous_failure)
    failed = runner.jobs.create(source, [path.name], runner.spec)
    assert runner.run(failed)["counts"]["permanent_failed"] == 1
    identity = runner.jobs.items(failed)[0]["doc_id"]
    assert not catalog.versions(identity)
    monkeypatch.setattr(parsing, "load_file", current_loader)
    original_tables = pdf_documents.find_page_tables

    def bad_second_page(page):
        if page.page_number == 2:
            raise DocumentLoadError("Synthetic table error", code="pdf_structure_error")
        return original_tables(page)

    monkeypatch.setattr(pdf_documents, "find_page_tables", bad_second_page)
    retry = runner.jobs.create(source, [path.name], runner.spec)
    assert runner.run(retry)["state"] == "succeeded"
    records = catalog.snapshot().records()
    assert [record["page"] for record in records if "pdf_table_id" not in record] == [1, 2]
    assert {record["page"] for record in records if "pdf_table_id" in record} == {1}
    assert catalog.document(identity).current_revision == 1


def test_index_failure_recovers_without_parsing_or_chunking_again(context, monkeypatch):
    catalog, runner, _ = context
    job = enqueue(context, ("one.txt", "two.txt"))
    original = runner.indexes.build
    monkeypatch.setattr(
        runner.indexes, "build", lambda *a: (_ for _ in ()).throw(RuntimeError("private-detail"))
    )
    failed = runner.run(job)
    assert failed["state"] == "retryable_failed" and failed["error_code"] == "IMPORT_INDEX_FAILED"
    assert failed["counts"]["succeeded"] == 2 and catalog.summary()["chunks"] == 2
    monkeypatch.setattr(runner.indexes, "build", original)
    runner.parser = lambda *a, **k: pytest.fail("already published file parsed again")
    monkeypatch.setattr(runner.embedder, "chunk_records", lambda *a: pytest.fail("chunked again"))
    result = runner.run(job)
    assert result["state"] == "succeeded" and result["attempts"] == 2
    assert all(i["attempts"] == 1 for i in result["items"])


def test_failure_keeps_stage_and_index_progress_survives_reopen(context, monkeypatch):
    catalog, runner, _ = context
    job = enqueue(context, ("one.txt", "two.txt"))
    original = runner.embedder.chunk_records
    calls = 0

    def chunk(records):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ValueError("private failure detail")
        return original(records)

    monkeypatch.setattr(runner.embedder, "chunk_records", chunk)
    result = runner.run(job)
    assert result["state"] == "retryable_failed"
    assert result["items"][0]["stage"] == "chunking"
    assert result["items"][0]["error_code"] == "IMPORT_CHUNK_FAILED"
    assert result["items"][0]["attempts"] == 1
    assert result["progress"]["phase"] == "ready"
    assert result["progress"]["completed"] == result["progress"]["total"] == 1
    assert result["elapsed_seconds"] >= 0
    with Catalog(runner.settings.data_dir) as other:
        from kb_agent.storage.import_jobs import ImportJobs

        assert ImportJobs(other).status(job)["progress"] == result["progress"]
    assert "private failure detail" not in json.dumps(result)


def test_schema_three_upgrade_preserves_failed_job(tmp_path, monkeypatch):
    from test_corpus import HistoricalCatalog

    from kb_agent.storage.import_jobs import ImportJobs

    with monkeypatch.context() as old:
        old.setattr(database, "MIGRATIONS", database.MIGRATIONS[:3])
        with HistoricalCatalog(tmp_path, initialize=True) as catalog:
            # Freeze the historical schema fixture instead of calling today's
            # enqueue implementation against tables that did not exist in v3.
            source = catalog.register_source(tmp_path / "source")
            doc = catalog.register_document(source.source_id, "synthetic.txt")
            job = "a" * 32
            catalog._connection.execute(
                "INSERT INTO import_jobs(job_id,spec_json,state) VALUES (?,'{}','queued')", (job,)
            )
            catalog._connection.execute(
                "INSERT INTO import_items(job_id,ordinal,doc_id,source_id,root_path,relative_path,base_revision,state,stage) VALUES (?,1,?,?,?,?,0,'pending','pending')",
                (job, doc.doc_id, source.source_id, source.root_path, doc.relative_path),
            )
            catalog._connection.execute(
                "UPDATE import_jobs SET state='retryable_failed', error_code='IMPORT_PROCESS_FAILED' WHERE job_id=?",
                (job,),
            )
    with Catalog(tmp_path, initialize=True) as catalog:
        view = ImportJobs(catalog).status(job)
        assert view["error_code"] == "IMPORT_PROCESS_FAILED"
        assert view["progress"] is None and view["elapsed_seconds"] is None
    assert list((tmp_path / "storage/backups").glob("metadata-v3-*.sqlite3"))


@pytest.mark.parametrize("phase", ["parse", "chunk", "publish"])
def test_interrupt_resumes_checkpoints_without_duplicate_versions(context, monkeypatch, phase):
    catalog, runner, _ = context
    job = enqueue(context)
    target, name = {
        "parse": (runner, "parser"),
        "chunk": (runner.embedder, "chunk_records"),
        "publish": (runner.jobs, "publish"),
    }[phase]
    original = getattr(target, name)
    monkeypatch.setattr(target, name, lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        runner.run(job)
    assert runner.jobs.status(job)["error_code"] == "IMPORT_INTERRUPTED"
    monkeypatch.setattr(target, name, original)
    assert runner.run(job)["state"] == "succeeded"
    item = runner.jobs.items(job)[0]
    assert len(catalog.versions(item["doc_id"])) == 1
    assert catalog.summary()["chunks"] == 1


def test_publish_and_success_checkpoint_rollback_together(context, monkeypatch):
    catalog, runner, _ = context
    job = enqueue(context)
    original = runner.jobs.step

    def fail_after_publish(job_id, token, ordinal, stage, **kwargs):
        if kwargs.get("state") == "succeeded":
            raise RuntimeError("synthetic checkpoint failure")
        return original(job_id, token, ordinal, stage, **kwargs)

    monkeypatch.setattr(runner.jobs, "step", fail_after_publish)
    assert runner.run(job)["counts"]["retryable_failed"] == 1
    assert catalog.summary()["chunks"] == 0
    item = runner.jobs.items(job)[0]
    assert catalog.document(item["doc_id"]).processing_state == "retryable_failed"
    monkeypatch.setattr(runner.jobs, "step", original)
    assert runner.run(job)["state"] == "succeeded"


@pytest.mark.parametrize("change", ["revision", "rename", "relocate", "delete"])
def test_stale_task_does_not_read_or_overwrite_changed_document(context, change):
    catalog, runner, source = context
    job = enqueue(context)
    item = runner.jobs.items(job)[0]
    if change == "revision":
        catalog.record_version(
            item["doc_id"],
            "b" * 64,
            parser_version="other",
            chunker_version="other",
            embedding_version="other",
        )
    elif change == "rename":
        catalog.rename_document(item["doc_id"], "renamed.txt")
    elif change == "relocate":
        catalog.relocate_source(item["source_id"], source / "moved")
    else:
        catalog._connection.execute(
            "UPDATE documents SET deleted=1 WHERE doc_id=?", (item["doc_id"],)
        )
    runner.parser = lambda *a, **k: pytest.fail("stale source opened")
    result = runner.run(job)
    assert result["state"] == "completed_with_errors"
    assert result["counts"]["skipped" if change == "delete" else "permanent_failed"] == 1
    assert catalog.summary()["chunks"] == 0


@pytest.mark.parametrize("phase", ["parsing", "chunking"])
def test_input_change_never_publishes_mismatched_bytes_and_retry_accepts_new_file(
    context, monkeypatch, phase
):
    catalog, runner, source = context
    job = enqueue(context)
    target, name = (runner, "parser") if phase == "parsing" else (runner.embedder, "chunk_records")
    original = getattr(target, name)

    def change(*args, **kwargs):
        result = original(*args, **kwargs)
        (source / "synthetic.txt").write_text("库存 changed synthetic.", encoding="utf-8")
        return result

    monkeypatch.setattr(target, name, change)
    result = runner.run(job)
    assert result["items"][0]["error_code"] == "IMPORT_INPUT_CHANGED"
    assert catalog.summary()["chunks"] == 0
    monkeypatch.setattr(target, name, original)
    assert runner.run(job)["state"] == "succeeded"
    assert "changed" in catalog.snapshot().records()[0]["text"]


@pytest.mark.parametrize(
    "name,text,code",
    [
        ("empty.txt", "", "IMPORT_NO_TEXT"),
        ("bad.docx", "not an Office archive", "IMPORT_OFFICE_CONTAINER_INVALID"),
        ("old.doc", "old binary format", "IMPORT_FORMAT_UNSUPPORTED"),
    ],
)
def test_permanent_failures_are_reported_and_not_retried_automatically(context, name, text, code):
    _, runner, source = context
    (source / name).write_text(text, encoding="utf-8")
    job = runner.jobs.create(source, [name], runner.spec)
    result = runner.run(job)
    assert result["state"] == "completed_with_errors"
    assert result["items"][0]["error_code"] == code
    runner.parser = lambda *a, **k: pytest.fail("permanent failure retried")
    assert runner.run(job) == result


def test_timeout_rejects_late_parser_result_and_only_removes_owned_staging(context, monkeypatch):
    _, runner, source = context
    enqueue(context)
    sentinel = runner.settings.data_dir / "keep"
    sentinel.write_text("synthetic")
    now = [0.0]
    original = parsing.load_file
    copies = []

    def late(copy, **kwargs):
        assert copy.exists()
        copies.append(copy)
        result = original(copy, **kwargs)
        now[0] = runner.settings.parse_timeout_seconds + 1
        return result

    monkeypatch.setattr(parsing, "load_file", late)
    with pytest.raises(ImportFailure, match="IMPORT_PARSE_TIMEOUT") as error:
        parse_source(
            source / "synthetic.txt",
            settings=runner.settings,
            reuse_digest=None,
            clock=lambda: now[0],
        )
    assert error.value.state == "retryable_failed"
    assert copies and not copies[0].exists()
    assert sentinel.read_text() == "synthetic"
    assert not list((runner.settings.data_dir / "storage/import-staging").iterdir())


def test_mixed_model_rejected_before_processing_unrelated_files(context):
    _, runner, source = context
    job = enqueue(context)
    assert runner.run(job)["state"] == "succeeded"
    runner.embedder.fingerprint["revision"] = "another"
    runner.embedder.rehash()
    runner.spec = pipeline_spec(runner.embedder, runner.settings)
    other = enqueue(context, ("other.txt",))
    runner.parser = lambda *a, **k: pytest.fail("mixed model should fail early")
    with pytest.raises(StorageError, match="IMPORT_MODEL_MISMATCH"):
        runner.run(other)
    assert runner.jobs.status(other)["state"] == "queued"


def test_duplicate_request_and_nested_version_writes_roll_back(context):
    catalog, runner, source = context
    with pytest.raises(StorageError, match="IMPORT_REQUEST_INVALID"):
        runner.jobs.create(source, ["a.txt", "A.TXT"], runner.spec)
    assert catalog.summary()["documents"] == 0
    job = enqueue(context)
    item = runner.jobs.items(job)[0]
    with pytest.raises(RuntimeError):
        with transaction(catalog._connection):
            catalog.record_version(
                item["doc_id"],
                "c" * 64,
                parser_version="p",
                chunker_version="c",
                embedding_version="e",
                expected_revision=0,
            )
            raise RuntimeError("rollback outer")
    assert not catalog.versions(item["doc_id"])
    with pytest.raises(StorageError, match="DOCUMENT_VERSION_CONFLICT"):
        catalog.record_version(
            item["doc_id"],
            "c" * 64,
            parser_version="p",
            chunker_version="c",
            embedding_version="e",
            expected_revision=1,
        )


def test_schema_two_upgrade_preserves_content_and_creates_job_tables(tmp_path, monkeypatch):
    with monkeypatch.context() as old:
        old.setattr(database, "MIGRATIONS", database.MIGRATIONS[:2])
        with Catalog(tmp_path, initialize=True) as catalog:
            catalog.register_source(tmp_path / "source")
    with pytest.raises(StorageError, match="STORAGE_MIGRATION_REQUIRED"):
        Catalog(tmp_path)
    with Catalog(tmp_path, initialize=True) as catalog:
        assert (
            catalog.summary()["schema_version"] == database.MIGRATIONS[-1][0]
            and catalog.summary()["sources"] == 1
        )
        assert catalog._connection.execute("SELECT count(*) FROM import_jobs").fetchone()[0] == 0
    backup = next((tmp_path / "storage/backups").glob("metadata-v2-*.sqlite3"))
    with sqlite3.connect(backup) as connection:
        assert connection.execute("SELECT max(version) FROM schema_version").fetchone()[0] == 2


def test_os_lock_and_crashed_running_task_can_be_recovered(context):
    _, runner, _ = context
    job = enqueue(context)
    code = """import sys,time,json
sys.path.insert(0,sys.argv[1])
from kb_agent.storage.catalog import Catalog
from kb_agent.storage.import_jobs import ImportJobs,import_lock
with import_lock(sys.argv[2]), Catalog(sys.argv[2]) as catalog:
    jobs=ImportJobs(catalog)
    token=jobs.claim(sys.argv[3],json.loads(jobs.job(sys.argv[3])['spec_json']))
    jobs.step(sys.argv[3],token,1,'parsing')
    print('ready',flush=True)
    time.sleep(60)
"""
    process = subprocess.Popen(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            code,
            str(Path(__file__).resolve().parents[1] / "src"),
            str(runner.settings.data_dir),
            job,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout.readline().strip() == "ready"
        with pytest.raises(StorageError, match="IMPORT_BUSY"):
            runner.run(job)
        assert runner.jobs.status(job)["state"] == "running"
    finally:
        process.terminate()
        process.communicate(timeout=10)
    assert runner.run(job)["state"] == "succeeded"
    assert runner.jobs.status(job)["attempts"] == 2


def test_encrypted_pdf_is_rejected_before_full_copy_or_hash(context, monkeypatch):
    from pypdf import PdfWriter

    _, runner, source = context
    path = source / "synthetic-locked.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    writer.encrypt("self-authored-fixture")
    writer.write(path)
    monkeypatch.setattr(
        import_source.hashlib, "sha256", lambda *a: pytest.fail("encrypted file hashed")
    )
    with pytest.raises(ImportFailure, match="IMPORT_ENCRYPTED"):
        format_gate(path, runner.settings)


def test_pdf_gate_never_attempts_passwords_or_repair_reads(context, monkeypatch):
    from pypdf import PdfReader, PdfWriter

    _, runner, _ = context
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    writer.encrypt("self-authored-only")
    data = io.BytesIO()
    writer.write(data)
    raw = data.getvalue()
    monkeypatch.setattr(
        PdfReader, "_handle_encryption", lambda *a: pytest.fail("password attempted")
    )

    class NoUnboundedReads(io.BytesIO):
        def read(self, size=-1):
            assert size >= 0
            return super().read(size)

    with pytest.raises(ImportFailure, match="IMPORT_ENCRYPTED"):
        format_gate(Path("synthetic.pdf"), runner.settings, NoUnboundedReads(raw))
    damaged = raw[: raw.rfind(b"startxref")] + b"startxref\n1\n%%EOF\n"
    with pytest.raises(ImportFailure, match="IMPORT_PDF_INVALID"):
        format_gate(Path("synthetic.pdf"), runner.settings, NoUnboundedReads(damaged))


def test_failed_update_excludes_old_body_from_new_snapshot(context):
    catalog, runner, source = context
    assert runner.run(enqueue(context))["state"] == "succeeded"
    old = catalog.snapshot()
    (source / "synthetic.txt").write_bytes(b"\xff")
    job = runner.jobs.create(source, ["synthetic.txt"], runner.spec)
    result = runner.run(job)
    assert result["state"] == "completed_with_errors"
    assert result["counts"]["permanent_failed"] == 1
    assert not catalog.snapshot().records() and old.records()


@pytest.mark.skipif(os.name != "nt", reason="Windows source sharing semantics")
def test_source_gate_and_copy_hold_a_read_only_lease(context):
    _, runner, source = context
    enqueue(context)
    path = source / "synthetic.txt"
    with import_source.source_stream(path) as stream:
        assert stream.read(1)
        with pytest.raises(PermissionError):
            path.write_text("must fail", encoding="utf-8")
        with pytest.raises(PermissionError):
            path.rename(source / "changed.txt")
    assert path.read_text(encoding="utf-8") == "库存 AX-17 自编内容。"


def test_cancelled_parser_keeps_copy_until_return_and_rejects_result(context, monkeypatch):
    _, runner, source = context
    enqueue(context)
    entered, release, cancelled = threading.Event(), threading.Event(), threading.Event()
    original = parsing.load_file
    copies, errors = [], []

    def blocked(copy, **kwargs):
        copies.append(copy)
        entered.set()
        assert release.wait(5)
        assert copy.exists()
        return original(copy, **kwargs)

    def check():
        if cancelled.is_set():
            raise ImportCancelled()

    def parse():
        try:
            parse_source(
                source / "synthetic.txt", settings=runner.settings, reuse_digest=None, check=check
            )
        except ImportFailure as exc:
            errors.append(exc.code)

    monkeypatch.setattr(parsing, "load_file", blocked)
    thread = threading.Thread(target=parse)
    thread.start()
    try:
        assert entered.wait(5)
        cancelled.set()
        assert thread.is_alive() and copies[0].exists()
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive() and errors == ["IMPORT_CANCELLED"]
    assert not copies[0].exists()


def test_native_and_python_parser_output_is_silenced_by_real_cli(context):
    _, runner, source = context
    enqueue(context)
    code = """import sys,os
sys.path.insert(0,sys.argv[1])
sys.path.insert(0,sys.argv[2])
import kb_agent.ingestion.parse_source as parsing
import kb_agent.ingestion.ocr as ocr
ocr._auto=lambda:'off'  # as tests/conftest.py does in-process
from kb_agent.ingestion.import_cli import main
from kb_agent.observability.anonymous_log import run_isolated_cli
from kb_agent.config import LocalSettings
from test_import_pipeline import ImportEmbedding
from test_persistent_index import FakeFactory
from kb_agent.retrieval.persistent import IndexStore
import kb_agent.ingestion.import_cli as cli
cli.create_embedding=lambda settings:ImportEmbedding()
original_runner=cli.ImportRunner
cli.ImportRunner=lambda catalog,settings,embedder:original_runner(catalog,settings,embedder,indexes=IndexStore(settings.data_dir,client_factory=FakeFactory()))
original=parsing.load_file
def noisy(*a,**k):
    print('PRIVATE_SYNTHETIC_SENTINEL')
    os.write(1,b'PRIVATE_SYNTHETIC_SENTINEL')
    os.write(2,b'PRIVATE_SYNTHETIC_SENTINEL')
    return original(*a,**k)
parsing.load_file=noisy
sys.argv=['probe','run','--data-dir',sys.argv[3],'--job-id',sys.argv[4]]
raise SystemExit(run_isolated_cli(main,'importer'))
"""
    job = runner.jobs.create(source, ["synthetic.txt"], runner.spec)
    completed = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            code,
            str(Path(__file__).resolve().parents[1] / "src"),
            str(Path(__file__).resolve().parent),
            str(runner.settings.data_dir),
            job,
        ],
        capture_output=True,
        timeout=40,
    )
    assert completed.returncode == 0, completed.stderr
    assert b"PRIVATE_SYNTHETIC_SENTINEL" not in completed.stdout + completed.stderr
    assert json.loads(completed.stdout)["state"] == "succeeded"


def test_developer_cli_create_status_help_and_invalid_args_have_safe_output(context):
    _, runner, source = context
    commands = [
        python_module("kb_agent", "import", "--help"),
        python_module("kb_agent", "import", "--unknown", "PRIVATE_SYNTHETIC_SENTINEL"),
    ]
    for command in commands:
        result = subprocess.run(command, capture_output=True, timeout=20)
        assert b"PRIVATE_SYNTHETIC_SENTINEL" not in result.stdout + result.stderr
    created = subprocess.run(
        python_module(
            "kb_agent",
            "import",
            "create",
            "--data-dir",
            runner.settings.data_dir,
            "--source-root",
            source,
            "--file",
            "synthetic.txt",
        ),
        capture_output=True,
        timeout=20,
    )
    assert created.returncode == 0, created.stderr
    job = json.loads(created.stdout)
    status = subprocess.run(
        python_module(
            "kb_agent",
            "import",
            "status",
            "--data-dir",
            runner.settings.data_dir,
            "--job-id",
            job["job_id"],
        ),
        capture_output=True,
        timeout=20,
    )
    assert status.returncode == 0 and json.loads(status.stdout) == job
    assert str(source).encode() not in status.stdout


@pytest.mark.integration
def test_real_chroma_import_recovers_in_another_process_without_parsing(tmp_path):
    probe = Path(__file__).with_name("import_pipeline_probe.py")
    results = []
    for mode in ("fail-index", "resume"):
        result = subprocess.run(
            [sys.executable, "-B", str(probe), mode, str(tmp_path)], capture_output=True, timeout=60
        )
        assert result.returncode == 0, result.stderr
        results.append(json.loads(result.stdout))
    assert results[0]["state"] == "retryable_failed"
    assert results[1]["state"] == "succeeded" and results[1]["attempts"] == 2
    assert results[1]["chunk_calls"] == 0
    assert results[1]["dense_matches_keyword"] is True


@pytest.mark.parametrize("suffix", [".txt", ".md", ".pdf", ".docx", ".pptx", ".xlsx"])
def test_six_formats_use_existing_parsers_with_cooperative_budget(context, suffix):
    _, runner, source = context
    path = source / ("self-authored" + suffix)
    if suffix in {".txt", ".md"}:
        path.write_text("Synthetic inventory AX-17", encoding="utf-8")
    elif suffix == ".docx":
        with ZipFile(path, "w") as archive:
            archive.writestr(
                "word/document.xml",
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Synthetic AX-17</w:t></w:r></w:p></w:body></w:document>',
            )
    elif suffix == ".pptx":
        from pptx import Presentation
        from pptx.util import Inches

        presentation = Presentation()
        slide = presentation.slides.add_slide(presentation.slide_layouts[6])
        slide.shapes.add_textbox(
            Inches(1), Inches(1), Inches(5), Inches(2)
        ).text = "Synthetic AX-17"
        presentation.save(path)
    elif suffix == ".xlsx":
        from openpyxl import Workbook

        book = Workbook()
        book.active.append(["Code", "Quantity"])
        book.active.append(["AX-17", 3])
        book.save(path)
        book.close()
    else:
        from pypdf import PdfWriter
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

        writer = PdfWriter()
        page = writer.add_blank_page(width=612, height=792)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})}
        )
        stream = DecodedStreamObject()
        stream.set_data(b"BT /F1 12 Tf 72 720 Td (Synthetic AX-17) Tj ET")
        page[NameObject("/Contents")] = writer._add_object(stream)
        writer.write(path)
    job = runner.jobs.create(source, [path.name], runner.spec)
    result = runner.run(job)
    assert result["state"] == "succeeded", result
    records = runner.catalog.snapshot().records()
    assert records and any("AX-17" in row["text"] for row in records)
    assert all(row["source_path"] == str(path) for row in records)


@pytest.mark.parametrize("phase", ["parser", "verify", "model", "chunk", "publishing", "index"])
def test_cancellation_stops_run_before_next_item_or_publication(context, monkeypatch, phase):
    catalog, runner, _ = context
    job = enqueue(context, ("one.txt", "two.txt"))
    cancelled = threading.Event()

    def check():
        if cancelled.is_set():
            raise ImportCancelled()

    runner._check = check
    if phase in {"parser", "verify", "model", "chunk"}:
        target, name = {
            "parser": (runner, "parser"),
            "verify": (runner, "_verify"),
            "model": (runner.embedder, "prepare"),
            "chunk": (runner.embedder, "chunk_records"),
        }[phase]
        original = getattr(target, name, lambda: None)

        def stop(*args, **kwargs):
            result = original(*args, **kwargs)
            cancelled.set()
            return result

        monkeypatch.setattr(target, name, stop, raising=False)
    elif phase == "publishing":
        original = runner.jobs.step

        def step(*args, **kwargs):
            result = original(*args, **kwargs)
            if args[3] == "publishing":
                cancelled.set()
            return result

        monkeypatch.setattr(runner.jobs, "step", step)
    else:
        original = runner.jobs.index_progress

        def progress(job_id, token, stage, *args):
            result = original(job_id, token, stage, *args)
            if stage == "keyword":
                cancelled.set()
            return result

        monkeypatch.setattr(runner.jobs, "index_progress", progress)
    result = runner.run(job)
    assert result["state"] == "retryable_failed"
    assert result["error_code"] == "IMPORT_CANCELLED"
    assert all(item["state"] != "running" for item in result["items"])
    if phase != "index":
        assert not catalog.snapshot().records()
        assert result["items"][0]["error_code"] == "IMPORT_CANCELLED"
        assert result["items"][1]["state"] == "pending"
    else:
        assert result["counts"]["succeeded"] == 2
        assert not list(runner.indexes.root.glob("refs/*.json"))
        cancelled.clear()
        monkeypatch.setattr(runner.jobs, "index_progress", original)
        assert runner.run(job)["state"] == "succeeded"


@pytest.mark.parametrize("checkpoint_failed", [False, True])
def test_cleanup_failure_is_durable_and_stops_remaining_items(
    context, monkeypatch, checkpoint_failed
):
    catalog, runner, _ = context
    job = enqueue(context, ("one.txt", "two.txt"))
    original = parsing.shutil.rmtree
    directories = []

    def denied(directory):
        directories.append(directory)
        raise PermissionError("synthetic cleanup failure")

    monkeypatch.setattr(parsing.shutil, "rmtree", denied)
    if checkpoint_failed:
        monkeypatch.setattr(
            runner.jobs,
            "fail_item",
            lambda *a, **k: (_ for _ in ()).throw(StorageError("IMPORT_ARCHIVE_CHANGED")),
        )
    result = runner.run(job)
    assert result["error_code"] == "LIBRARY_CLEANUP_FAILED"
    if not checkpoint_failed:
        assert result["items"][0]["error_code"] == "LIBRARY_CLEANUP_FAILED"
    assert result["items"][1]["state"] == "pending"
    assert len(directories) == 3 and len(set(directories)) == 1
    assert not catalog.snapshot().records()
    monkeypatch.setattr(parsing.shutil, "rmtree", original)
    original(directories[0])


@pytest.mark.parametrize("kind", ["size", "nan"])
def test_parser_keeps_result_size_and_finite_json_checks(context, monkeypatch, kind):
    from types import SimpleNamespace

    _, runner, source = context
    enqueue(context)
    records = [{"text": "synthetic", "value": float("nan") if kind == "nan" else 1}]
    monkeypatch.setattr(
        parsing, "load_file", lambda *a, **k: SimpleNamespace(records=records, diagnostics={})
    )
    if kind == "size":
        monkeypatch.setattr(parsing, "MAX_RESULT_BYTES", 1)
    with pytest.raises(ImportFailure) as error:
        parse_source(source / "synthetic.txt", settings=runner.settings, reuse_digest=None)
    assert error.value.code == (
        "IMPORT_PARSED_SIZE_LIMIT" if kind == "size" else "IMPORT_PARSE_FAILED"
    )
    assert not list((runner.settings.data_dir / "storage/import-staging").iterdir())


def test_a_run_records_the_seconds_of_each_item_stage_and_index_phase(context):
    """#1: per-stage timing for import throughput; the ETA exists only while embedding."""
    _, runner, _ = context
    result = runner.run(enqueue(context, ("one.txt", "two.txt")))
    progress = result["progress"]
    assert result["state"] == "succeeded" and progress["phase"] == "ready"
    assert {"preflight", "parsing", "chunking", "publishing"} <= set(progress["item_seconds"])
    assert {"opening", "embedding", "keyword", "validating"} <= set(progress["phase_seconds"])
    assert all(
        v >= 0 for v in [*progress["item_seconds"].values(), *progress["phase_seconds"].values()]
    )
    assert progress["eta_seconds"] is None


def test_the_embedding_eta_counts_computed_chunks_only():
    from kb_agent.storage.import_jobs import eta_seconds

    # 100 computed (and 100 reused) in 50 s: 2 per second. Of the 800 left, half are
    # expected to miss the cache as before, so 400 more at 2 per second.
    progress = dict(phase="embedding", completed=200, total=1000, reused=100, phase_started_at=0)
    assert eta_seconds(progress, now=50) == 200
    assert eta_seconds(dict(progress, reused=200), now=50) is None  # Nothing computed yet.
    assert eta_seconds(dict(progress, phase="keyword"), now=50) is None
