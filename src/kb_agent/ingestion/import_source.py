"""Bounded reads and immutable temporary copies; no directory scanning."""

import hashlib
import os
from contextlib import contextmanager
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from kb_agent.ingestion.load_documents import DocumentLoadError, _quiet_parser
from kb_agent.ingestion.paths import checked_source

SUPPORTED = {".txt", ".md", ".pdf", ".docx", ".pptx", ".xlsx"}


class ImportFailure(ValueError):
    def __init__(self, code, state="retryable_failed"):
        self.code, self.state = code, state
        super().__init__(code)


class _PdfGateStream:
    """Bounded reads for the metadata preflight: never more than the file-size limit."""

    def __init__(self, stream, limit):
        self.stream, self.read_bytes, self.limit = stream, 0, limit

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def read(self, size=-1):
        if size < 0 or size > self.limit:
            raise ImportFailure("IMPORT_PDF_INVALID", "permanent_failed")
        value = self.stream.read(size)
        self.read_bytes += len(value)
        if self.read_bytes > self.limit:
            raise ImportFailure("IMPORT_PDF_PREFLIGHT_LIMIT", "permanent_failed")
        return value


def require_source(path, settings):
    try:
        path = checked_source(path)
    except (ValueError, OSError):
        raise ImportFailure("IMPORT_SOURCE_PATH_INVALID", "permanent_failed") from None
    if path.suffix.lower() not in SUPPORTED:
        raise ImportFailure("IMPORT_FORMAT_UNSUPPORTED", "permanent_failed")
    if not path.is_file():
        raise ImportFailure("IMPORT_SOURCE_UNAVAILABLE")
    if path.stat().st_size > settings.max_file_bytes:
        raise ImportFailure("IMPORT_FILE_SIZE_LIMIT", "permanent_failed")
    return path


@contextmanager
def source_stream(path):
    if os.name != "nt":
        with path.open("rb") as stream:
            yield stream
        return
    import ctypes
    import msvcrt
    from ctypes import wintypes

    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    api.CreateFileW.restype = wintypes.HANDLE
    api.CloseHandle.argtypes = [wintypes.HANDLE]
    # Allow readers only. Writers/renames must wait until gate/hash/copy finish.
    handle = api.CreateFileW(str(path), 0x80000000, 1, None, 3, 0x80, None)
    if handle in (None, ctypes.c_void_p(-1).value):
        raise ImportFailure("IMPORT_SOURCE_UNAVAILABLE")
    try:
        descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        api.CloseHandle(handle)
        raise
    with os.fdopen(descriptor, "rb") as stream:
        yield stream


def format_gate(path, settings, stream=None):
    """Reject encrypted and oversized containers before parsing or hashing."""
    if stream is None:
        with source_stream(path) as stream:
            return format_gate(path, settings, stream)
    with _quiet_parser():
        if path.suffix.lower() == ".pdf":
            from pypdf import PdfReader
            from pypdf.errors import PdfReadError

            class GateReader(PdfReader):
                def _handle_encryption(self, password):
                    # Never try even an empty password. Pinned pypdf entry point.
                    raise ImportFailure("IMPORT_ENCRYPTED", "permanent_failed")

                def _rebuild_xref_table(self, stream):
                    raise ImportFailure("IMPORT_PDF_INVALID", "permanent_failed")

            try:
                reader = GateReader(_PdfGateStream(stream, settings.max_file_bytes), strict=True)
                reader.close()
            except PdfReadError:
                raise ImportFailure("IMPORT_PDF_INVALID", "permanent_failed") from None
        elif path.suffix.lower() in {".docx", ".pptx", ".xlsx"}:
            try:
                with ZipFile(stream) as archive:
                    members = archive.infolist()
                    if any(info.flag_bits & 1 for info in members):
                        raise ImportFailure("IMPORT_ENCRYPTED", "permanent_failed")
                    if (
                        sum(info.file_size for info in members)
                        > settings.max_office_uncompressed_bytes
                    ):
                        raise ImportFailure("IMPORT_OFFICE_SIZE_LIMIT", "permanent_failed")
            except BadZipFile:
                raise ImportFailure("IMPORT_OFFICE_CONTAINER_INVALID", "permanent_failed") from None


def read_digest(path, settings, *, destination=None):
    """Hash one bounded source stream, optionally copying those exact bytes."""
    path = require_source(path, settings)
    target = None
    try:
        with source_stream(path) as source:
            before = os.fstat(source.fileno())
            if before.st_size > settings.max_file_bytes:
                raise ImportFailure("IMPORT_FILE_SIZE_LIMIT", "permanent_failed")
            format_gate(path, settings, source)
            source.seek(0)
            if destination is not None:
                target = Path(destination).open("xb")
            digest, total = hashlib.sha256(), 0
            while block := source.read(1024 * 1024):
                total += len(block)
                if total > settings.max_file_bytes:
                    raise ImportFailure("IMPORT_FILE_SIZE_LIMIT", "permanent_failed")
                digest.update(block)
                if target is not None:
                    target.write(block)
            after = os.fstat(source.fileno())
        latest = path.stat()

        def identity(s):
            # Windows fstat ctime is change time, Path.stat ctime is birth time.
            return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns

        if (
            identity(before) != identity(after)
            or identity(after) != identity(latest)
            or total != after.st_size
        ):
            raise ImportFailure("IMPORT_INPUT_CHANGED")
        return digest.hexdigest()
    except OSError:
        raise ImportFailure("IMPORT_SOURCE_UNAVAILABLE") from None
    finally:
        if target is not None:
            target.close()


def classify_parse(exc):
    if isinstance(exc, ImportFailure):
        return exc
    if isinstance(exc, DocumentLoadError):
        if exc.code == "source_path_invalid":
            return ImportFailure("IMPORT_SOURCE_PATH_INVALID", "permanent_failed")
        if exc.code == "parser_dependency_missing":
            return ImportFailure("IMPORT_PARSER_UNAVAILABLE")
        if exc.code == "ocr_unavailable":
            # OCR is on but cannot run (#34); installing the ocr extra and retrying helps.
            return ImportFailure("IMPORT_OCR_UNAVAILABLE")
        if exc.code in {
            "encrypted_pdf",
            "invalid_office_container",
            "pdf_structure_error",
            "pptx_structure_error",
            "file_size_limit",
            "office_size_limit",
            "parse_error",
        }:
            return ImportFailure("IMPORT_PARSE_INVALID", "permanent_failed")
    if isinstance(exc, OSError):
        return ImportFailure("IMPORT_SOURCE_UNAVAILABLE")
    if isinstance(exc, (ImportError, ModuleNotFoundError)):
        return ImportFailure("IMPORT_PARSER_UNAVAILABLE")
    return ImportFailure("IMPORT_PARSE_FAILED")
