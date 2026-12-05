"""Sequential explicit-file importer with durable per-document checkpoints."""

import json
import time
from pathlib import Path

from kb_agent.ingestion import chart_reading, document_metadata, ocr, ocr_tables
from kb_agent.ingestion.import_source import ImportFailure
from kb_agent.ingestion.parse_source import ImportCleanupFailure, parse_source
from kb_agent.ingestion.paths import checked_source
from kb_agent.retrieval.index_store import IndexStore, create_index_store
from kb_agent.storage.database import StorageError
from kb_agent.storage.import_jobs import ImportJobs, import_lock

# load-documents-v3 (#55): pypdf 6.21.2 drops some line breaks inside PDF page text; on the
# public filings 635 of 2478 pages changed, whitespace only, and no table row changed.
# load-documents-v4 (#81): pages whose CID fonts have no /ToUnicode map take pdfplumber's
# text; no page of the 12 public filings uses such a font, so their records are unchanged.
# pdf-tables-v4 (#83): a table row of figures only takes its label from the page line that
# holds its figures; rows that have a label, or no unique such line, are unchanged.
# pdf-tables-v5 (#84): a nearby date is a table's period only when it stands in a caption and
# the column headers name no periods; narrative years no longer reach the row prefix.
PARSER_VERSION = "load-documents-v4:pdf-tables-v5:pptx-structured-text-v1:xlsx-default-headers-v1"


def parser_version(settings):
    """The parser fingerprint of these settings: PARSER_VERSION exactly while OCR is off.

    With OCR on (#34) the engine's own version follows, so libraries and snapshots parsed
    without OCR keep their fingerprint, and a new import job parses every file again; with
    tables read from page images too (#89), the table engine's version follows that; with
    borderless tables looked for on text-layer pages (#89 step 2), their own suffix follows.
    """
    version = PARSER_VERSION
    engine = ocr.resolve(settings.ocr)
    if engine != "off":
        version += f":{ocr.FINGERPRINTS[engine]}"
        if settings.ocr_tables != "off":
            # Tables read from page images (#89) change what such pages parse into.
            version += f":{ocr_tables.FINGERPRINTS[settings.ocr_tables]}"
    if settings.layout_tables != "off":
        # Borderless tables on text-layer pages (#89 step 2) add rows to such pages.
        version += f":{ocr_tables.LAYOUT_FINGERPRINTS[settings.layout_tables]}"
    if settings.chart_reading != "off":
        # Charts read at import (#114) add a record to such pages.
        version += f":{chart_reading.fingerprint(settings)}"
    return version


def pipeline_spec(embedder, settings):
    return json.loads(
        json.dumps(
            dict(
                parser_version=parser_version(settings),
                embedding=embedder.fingerprint,
                max_file_bytes=settings.max_file_bytes,
                max_office_uncompressed_bytes=settings.max_office_uncompressed_bytes,
            ),
            sort_keys=True,
            allow_nan=False,
        )
    )


class ImportCancelled(ImportFailure):
    def __init__(self):
        super().__init__("IMPORT_CANCELLED")


class ImportRunner:
    def __init__(
        self,
        catalog,
        settings,
        embedder,
        *,
        parser=parse_source,
        indexes: IndexStore | None = None,
        staging_root=None,
        check=None,
    ):
        self.jobs = ImportJobs(catalog)
        self.catalog, self.settings, self.embedder = catalog, settings, embedder
        self.parser = parser
        self.indexes = indexes if indexes is not None else create_index_store(settings)
        self.spec = pipeline_spec(embedder, settings)
        self.staging_root = staging_root
        self._check = check or (lambda: None)
        self._archive = None
        # Seconds this run's files spent in each item stage, and the stage open now (#1).
        self._item_seconds, self._stage = {}, None

    def _current_source(self, item):
        self.jobs.current(item)
        try:
            return checked_source(Path(item["root_path"]) / item["relative_path"])
        except (ValueError, OSError):
            raise ImportFailure("IMPORT_SOURCE_PATH_INVALID", "permanent_failed") from None

    def _verify(self, path, digest, **extra):
        self._check()
        checked = parse_source(
            path,
            settings=self.settings,
            reuse_digest=digest,
            verify_only=True,
            check=self._check,
            **extra,
        )
        self._check()
        if checked["digest"] != digest:
            raise ImportFailure("IMPORT_INPUT_CHANGED")

    def _step(self, job_id, token, ordinal, stage, **state):
        """jobs.step, adding the time spent in the stage just left to ``_item_seconds``."""
        self._close_stage()
        if stage != "done":
            self._stage = (stage, time.perf_counter())
        self.jobs.step(job_id, token, ordinal, stage, **state)

    def _close_stage(self):
        if self._stage is not None:
            stage, since = self._stage
            spent = time.perf_counter() - since
            self._item_seconds[stage] = self._item_seconds.get(stage, 0.0) + spent
            self._stage = None

    def _item(self, job_id, token, item):
        self._check()
        ordinal = item["ordinal"]
        phase = "preflight"
        self._step(job_id, token, ordinal, "preflight")
        try:
            path = self._current_source(item)
            extra = dict(staging_root=self.staging_root)
            if self._archive:
                extra = dict(
                    archive=dict(
                        path=self._archive["path"],
                        version=self._archive["version"],
                        member=item["relative_path"],
                        payload_sha256=self._archive["payloads"][item["relative_path"]],
                    ),
                    staging_root=self.staging_root,
                )
            previous = self.catalog.versions(item["doc_id"])
            reuse = None
            if previous and self.jobs.is_published(item):
                latest = previous[-1]
                if (latest.parser_version, latest.chunker_version, latest.embedding_version) == (
                    self.spec["parser_version"],
                    self.spec["embedding"]["chunking"],
                    self.spec["embedding"]["sha256"],
                ):
                    reuse = latest.content_sha256
            self._step(job_id, token, ordinal, "parsing")
            phase = "parsing"
            self._check()
            parsed = self.parser(
                path, settings=self.settings, reuse_digest=reuse, check=self._check, **extra
            )
            self._check()
            path = self._current_source(item)
            self._verify(path, parsed["digest"], **extra)
            from kb_agent.storage.maintenance import recognize_rename

            self._check()
            item = recognize_rename(
                self.catalog,
                item,
                parsed["digest"],
                dict(self._archive, settings=self.settings) if self._archive else None,
            )
            self._check()
            item = self.jobs.reserve(job_id, token, item, parsed["digest"], self.spec)
            if self.jobs.is_published(item):
                self._check()
                self.jobs.activate_archive_member(item)
                self._step(job_id, token, ordinal, "done", state="succeeded")
                return
            if parsed["records"] is None:
                raise ImportFailure("IMPORT_PARSER_FAILED")
            if hasattr(self.embedder, "prepare"):
                phase = "model_loading"
                self._step(job_id, token, ordinal, phase)
                self._check()
                self.embedder.prepare()
                self._check()
            phase = "chunking"
            self._step(job_id, token, ordinal, "chunking")
            self._check()
            # Company, code, period and type from the document itself (#36); chunks inherit.
            parsed["records"] = document_metadata.annotate(parsed["records"])
            chunks = self.embedder.chunk_records(parsed["records"])
            self._check()
            if self.embedder.fingerprint != self.spec["embedding"]:
                raise ImportFailure("IMPORT_CONFIG_MISMATCH", "permanent_failed")
            path = self._current_source(item)
            self._verify(path, parsed["digest"], **extra)
            self._step(job_id, token, ordinal, "publishing")
            phase = "publishing"
            self._check()
            self.jobs.publish(job_id, token, item, parsed["records"], chunks, parsed.get("skipped"))
        except ImportCleanupFailure as exc:
            try:
                self.jobs.fail_item(job_id, token, item, exc.state, exc.code)
            except Exception:
                # Leftover owned plaintext must block admission even if the
                # source/checkpoint changed while the parser was returning.
                pass
            raise
        except ImportCancelled as exc:
            self.jobs.fail_item(job_id, token, item, exc.state, exc.code)
            raise
        except ImportFailure as exc:
            self.jobs.fail_item(job_id, token, item, exc.state, exc.code)
        except StorageError as exc:
            state = (
                "permanent_failed"
                if exc.code in {"IMPORT_DOCUMENT_CHANGED", "IMPORT_ARCHIVE_CHANGED"}
                else "skipped"
                if exc.code == "DOCUMENT_DELETED"
                else "retryable_failed"
            )
            code = (
                exc.code
                if exc.code
                in {
                    "IMPORT_DOCUMENT_CHANGED",
                    "DOCUMENT_DELETED",
                    "IMPORT_INPUT_CHANGED",
                    "IMPORT_ARCHIVE_CHANGED",
                }
                else "IMPORT_STORAGE_FAILED"
            )
            self.jobs.fail_item(job_id, token, item, state, code)
        except Exception as exc:
            code = (
                "IMPORT_MEMORY_LIMIT"
                if isinstance(exc, MemoryError)
                else {
                    "model_loading": "IMPORT_MODEL_LOAD_FAILED",
                    "chunking": "IMPORT_CHUNK_FAILED",
                    "publishing": "IMPORT_STORAGE_FAILED",
                    "parsing": "IMPORT_PARSE_FAILED",
                }.get(phase, "IMPORT_PROCESS_FAILED")
            )
            self.jobs.fail_item(job_id, token, item, "retryable_failed", code)

    def run(self, job_id):
        with import_lock(self.settings.data_dir):
            self.jobs.compatible(job_id, self.spec)
            self._check()
            token = self.jobs.claim(job_id, self.spec)
            if token is None:
                return self.jobs.status(job_id)
            cancellation = None
            try:
                self._check()
                self._archive = self.jobs.archive(job_id)
                if self._archive:
                    from kb_agent.ingestion.zip_source import selected_payloads

                    items = self.jobs.items(job_id)
                    for item in items:
                        self._check()
                        self._current_source(item)
                    payloads = selected_payloads(
                        self._archive["path"],
                        [item["relative_path"] for item in items],
                        settings=self.settings,
                        version=self._archive["version"],
                    )
                    self._check()
                    self.jobs.freeze_payloads(job_id, payloads)
                    self._archive["payloads"] = payloads
                self._item_seconds, self._stage = {}, None
                for item in self.jobs.items(job_id):
                    self._check()
                    if item["state"] == "pending":
                        self._item(job_id, token, item)
                    elif item["state"] == "succeeded":
                        try:
                            self._current_source(item)
                            if not self.jobs.is_published(item):
                                raise StorageError("IMPORT_DOCUMENT_CHANGED")
                        except (StorageError, ImportFailure):
                            self.jobs.step(
                                job_id,
                                token,
                                item["ordinal"],
                                "done",
                                state="permanent_failed",
                                code="IMPORT_DOCUMENT_CHANGED",
                            )
                self._close_stage()
                self._check()
                self.jobs.indexing(job_id, token)
                repository = self.catalog.snapshot()

                def progress(phase, completed, total, reused):
                    nonlocal cancellation
                    try:
                        self._check()
                    except ImportCancelled as exc:
                        cancellation = exc
                        raise
                    self.jobs.index_progress(
                        job_id, token, phase, completed, total, reused, dict(self._item_seconds)
                    )

                self.indexes.progress = progress
                self._check()
                with self.indexes.build(repository, self.embedder):
                    pass
                self._check()
                if self.catalog.snapshot().corpus_id != repository.corpus_id:
                    raise ImportFailure("IMPORT_CORPUS_CHANGED")
                self._check()
                self.jobs.finish(job_id, token, corpus_id=repository.corpus_id)
            except BaseException as failure:
                exc = cancellation if cancellation is not None else failure
                code = (
                    "IMPORT_INTERRUPTED"
                    if not isinstance(exc, Exception)
                    else "IMPORT_INDEX_FAILED"
                )
                if isinstance(exc, ImportFailure):
                    code = exc.code
                if isinstance(exc, StorageError) and exc.code.startswith("INDEX_"):
                    code = exc.code
                if isinstance(exc, StorageError) and exc.code == "IMPORT_ARCHIVE_CHANGED":
                    code = exc.code
                if isinstance(exc, MemoryError):
                    code = "IMPORT_MEMORY_LIMIT"
                self.jobs.finish(job_id, token, code=code)
                if not isinstance(exc, Exception):
                    raise
            return self.jobs.status(job_id)
