"""Bounded source parsing with temporary exact-byte copies and cooperative checks."""

import json
import shutil
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from kb_agent.ingestion.import_source import (
    ImportFailure,
    classify_parse,
    format_gate,
    read_digest,
    require_source,
)
from kb_agent.ingestion.load_documents import load_file
from kb_agent.ingestion.paths import checked_source
from kb_agent.storage.database import StorageError, checked_local_path

MAX_RESULT_BYTES = 32 * 1024 * 1024
# Content a successful parse left out, as counts only: no text, page numbers or exception
# detail; ordinary files count zero. Every key is written, zeros too, so a key added later
# reads as unknown on older versions, as the engine contract's Diagnostics map means.
# Pages without a text layer and unsupported PPT graphics are not skips here: blank pages
# and embedded objects are common in ordinary files. With OCR on (#34), such a page whose
# OCR failed is one: it was to be read and has no text. Pages OCR read, and the uncertain
# lines it marked, are content kept, so they stay in the parse diagnostics only.
SKIPPED_CONTENT = (
    "pdf_table_pages_skipped",
    "pdf_table_pages_skipped_structure_error",
    "pdf_table_pages_skipped_resource_limit",
    "pdf_table_pages_skipped_parser_error",
    "pdf_table_pages_skipped_document_limit",
    "pptx_invalid_graphics",
    "pdf_ocr_pages_failed",
)
MAX_SKIPPED_COUNT = 1_000_000


def skipped_content(diagnostics):
    """Every whitelisted skip count of one parse, bounded; a format's absent key counts zero."""
    counts = {}
    for key in SKIPPED_CONTENT:
        value = diagnostics.get(key, 0)
        counts[key] = min(value, MAX_SKIPPED_COUNT) if type(value) is int and value > 0 else 0
    return counts


class ImportCleanupFailure(ImportFailure):
    def __init__(self):
        super().__init__("LIBRARY_CLEANUP_FAILED")


@contextmanager
def _staging(root):
    directory = checked_local_path(tempfile.mkdtemp(prefix="parse-", dir=root))
    try:
        yield directory
    finally:
        # Only this call's freshly created, checked child belongs to the parser.
        if directory.parent != root or not directory.name.startswith("parse-"):
            raise ImportCleanupFailure()
        for attempt in range(3):
            try:
                checked_local_path(directory)
                shutil.rmtree(directory)
                break
            except FileNotFoundError:
                break
            except (OSError, ValueError, StorageError):
                if attempt == 2:
                    raise ImportCleanupFailure() from None
                time.sleep(0.05)


def parse_source(
    path,
    *,
    settings,
    reuse_digest,
    verify_only=False,
    archive=None,
    staging_root=None,
    check=None,
    clock=time.monotonic,
):
    deadline = clock() + settings.parse_timeout_seconds

    def checkpoint():
        if check is not None:
            check()
        if clock() >= deadline:
            raise ImportFailure("IMPORT_PARSE_TIMEOUT")

    def ocr_page():
        # Before OCR reads a page (#34): the page brings its own time, so a scanned file is
        # not held to a text file's budget, and a stop request takes effect between pages.
        nonlocal deadline
        deadline += settings.ocr_page_timeout_seconds
        checkpoint()

    try:
        checkpoint()
        path = checked_source(path)
        if archive:
            checked_source(archive["path"])
        root = checked_local_path(staging_root or settings.data_dir / "storage" / "import-staging")
        root.mkdir(parents=True, exist_ok=True)
        with _staging(root) as directory:
            if archive:
                from kb_agent.ingestion.zip_source import extract_member

                original = directory / "member" / Path(archive["member"]).name
                original.parent.mkdir()
                checkpoint()
                extract_member(archive, original, settings=settings)
                checkpoint()
                path = require_source(original, settings)
            else:
                path = require_source(path, settings)
            destination = checked_local_path(directory / path.name)
            checkpoint()
            digest = read_digest(path, settings, destination=None if verify_only else destination)
            checkpoint()
            # skipped stays None when nothing was parsed: reuse keeps the stored counts.
            records, skipped = None, None
            if not verify_only and digest != reuse_digest:
                format_gate(destination, settings)
                checkpoint()
                loaded = load_file(destination, settings=settings, page_check=ocr_page)
                records = loaded.records
                checkpoint()
                if not records:
                    raise ImportFailure("IMPORT_NO_TEXT", "permanent_failed")
                skipped = skipped_content(loaded.diagnostics)
            raw = json.dumps(
                dict(digest=digest, records=records, skipped=skipped),
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
            if len(raw) > MAX_RESULT_BYTES:
                raise ImportFailure("IMPORT_PARSED_SIZE_LIMIT", "permanent_failed")
            checkpoint()
            return json.loads(raw)
    except Exception as exc:
        raise classify_parse(exc) from None
