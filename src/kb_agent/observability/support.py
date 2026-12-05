"""Explicit diagnostic allowlist without question or source content."""

import ctypes
import os
import shutil

from kb_agent import __version__

ERRORS = {
    "IMPORT_PARSE_FAILED",
    "IMPORT_CANCELLED",
    "IMPORT_INTERRUPTED",
    "IMPORT_NO_TEXT",
    "IMPORT_ENCRYPTED",
    "IMPORT_SOURCE_PATH_INVALID",
    "IMPORT_PARSE_TIMEOUT",
    "IMPORT_INDEX_FAILED",
    "IMPORT_MEMORY_LIMIT",
    "IMPORT_MODEL_LOAD_FAILED",
    "IMPORT_INPUT_CHANGED",
    "IMPORT_ARCHIVE_CHANGED",
    "IMPORT_ARCHIVE_INVALID",
    "INDEX_BUILD_FAILED",
    "MAINTENANCE_INTERRUPTED",
    "MAINTENANCE_CANCELLED",
    "MAINTENANCE_FAILED",
    "LIBRARY_CLEANUP_FAILED",
    "STORAGE_FAILED",
}


def hardware(data_dir):
    value = {
        "cpu_threads": os.cpu_count(),
        "memory_bytes": None,
        "disk_free_bytes": None,
    }
    try:
        value["disk_free_bytes"] = shutil.disk_usage(data_dir).free
    except OSError:
        pass
    if os.name == "nt":

        class Memory(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong)
                for name in (
                    "total",
                    "available",
                    "page_total",
                    "page_available",
                    "virtual_total",
                    "virtual_available",
                    "extended",
                )
            ]

        memory = Memory()
        memory.length = ctypes.sizeof(memory)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
            value["memory_bytes"] = memory.total
    return value


def diagnostics(catalog, settings, *, probe=hardware):
    events = []
    for row in catalog._connection.execute(
        "SELECT state,error_code,attempts FROM import_jobs ORDER BY rowid DESC LIMIT 50"
    ):
        events.append(
            {
                "state": row[0]
                if row[0]
                in {
                    "queued",
                    "running",
                    "indexing",
                    "succeeded",
                    "completed_with_errors",
                    "retryable_failed",
                }
                else "unknown",
                "error_code": row[1] if row[1] in ERRORS else "UNKNOWN" if row[1] else None,
                "attempts": int(row[2]),
            }
        )
    for row in catalog._connection.execute(
        "SELECT state,error_code FROM maintenance_jobs ORDER BY rowid DESC LIMIT 20"
    ):
        events.append(
            {
                "state": row[0]
                if row[0] in {"queued", "running", "succeeded", "failed"}
                else "unknown",
                "error_code": row[1] if row[1] in ERRORS else "UNKNOWN" if row[1] else None,
            }
        )
    return {
        "format": 1,
        "application": "kb-agent",
        "version": __version__,
        "development_milestone": "M3",
        "hardware": probe(settings.data_dir),
        "configuration": {
            "embedding_model": settings.embedding_model,
            "retrieval_profile": settings.retrieval_profile,
            "rerank_enabled": settings.rerank_enabled,
            "embedding_device": settings.embedding_device,
            "reranker_device": settings.reranker_device,
            "context_tokens": settings.context_tokens,
            "max_file_bytes": settings.max_file_bytes,
        },
        "catalog": catalog.summary(),
        "events": events,
    }
