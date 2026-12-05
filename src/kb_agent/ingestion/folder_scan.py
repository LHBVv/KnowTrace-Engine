"""Bounded folder previews: metadata only, no document reads."""

import fnmatch
import os
import stat
import time
from collections import Counter
from pathlib import PureWindowsPath

from kb_agent.ingestion.paths import checked_source, linked
from kb_agent.storage.catalog import _path_key, _relative_path
from kb_agent.storage.database import StorageError, checked_local_path

FORMATS = {".txt", ".md", ".pdf", ".docx", ".pptx", ".xlsx"}
MAX_FILES = 1000
MAX_ENTRIES = 5000
MAX_DEPTH = 20
MAX_SECONDS = 60
MAX_SKIPPED = 100


def unsupported_reason(suffix):
    if suffix in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".gif"}:
        return "image"
    if suffix in {".vsd", ".vsdx"}:
        return "visio"
    if suffix in {".rar", ".7z", ".tar", ".gz"}:
        return "archive_unsupported"
    return "unsupported"


def scan_options(recursive, exclude_patterns):
    if type(recursive) is not bool or type(exclude_patterns) is not list:
        raise StorageError("LIBRARY_SCAN_OPTIONS_INVALID")
    if len(exclude_patterns) > 20:
        raise StorageError("LIBRARY_SCAN_OPTIONS_INVALID")
    patterns = []
    for pattern in exclude_patterns:
        if type(pattern) is not str or not 1 <= len(pattern.strip()) <= 128:
            raise StorageError("LIBRARY_SCAN_OPTIONS_INVALID")
        pattern = pattern.strip().replace("\\", "/")
        if (
            PureWindowsPath(pattern).anchor
            or any(part in {"", ".", ".."} for part in pattern.rstrip("/").split("/"))
            or any(ord(c) < 32 or c in ':<>"|' for c in pattern)
        ):
            raise StorageError("LIBRARY_SCAN_OPTIONS_INVALID")
        patterns.append(pattern)
    return patterns


def excluded(relative, patterns):
    name = relative.rsplit("/", 1)[-1].casefold()
    relative = relative.casefold()
    for pattern in patterns:
        pattern = pattern.rstrip("/").casefold()
        if fnmatch.fnmatchcase(relative if "/" in pattern else name, pattern):
            return True
    return False


def scan_folder(root, *, settings, catalog, recursive=True, exclude_patterns=None):
    patterns = scan_options(recursive, [] if exclude_patterns is None else exclude_patterns)
    root = checked_local_path(root)
    try:
        root = checked_source(root)
    except (ValueError, OSError):
        raise StorageError("LIBRARY_FOLDER_UNAVAILABLE") from None
    if not root.is_dir():
        raise StorageError("LIBRARY_FOLDER_UNAVAILABLE")
    known = catalog.documents_by_path()
    files, skipped, reasons = [], [], Counter()
    visited, complete = 0, True
    deadline = time.monotonic() + MAX_SECONDS

    def skip(relative, reason):
        reasons[reason] += 1
        if len(skipped) < MAX_SKIPPED:
            skipped.append({"name": relative, "reason": reason})

    def walk(directory, depth):
        nonlocal visited, complete
        try:
            # Recheck each directory just before enumeration, including changed links.
            if linked(directory):
                skip(directory.relative_to(root).as_posix(), "restricted")
                return
            with os.scandir(directory) as entries:
                for entry in entries:
                    if visited >= MAX_ENTRIES or time.monotonic() >= deadline:
                        complete = False
                        return
                    visited += 1
                    path = directory / entry.name
                    relative = path.relative_to(root).as_posix()
                    try:
                        _relative_path(relative)
                        if excluded(relative, patterns):
                            skip(relative, "excluded")
                            continue
                        try:
                            checked_source(path)
                        except ValueError:
                            skip(relative, "restricted")
                            continue
                        if entry.is_symlink() or linked(path):
                            skip(relative, "restricted")
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            if not recursive:
                                skip(relative, "subfolder")
                            elif depth >= MAX_DEPTH:
                                skip(relative, "depth_limit")
                                complete = False
                            else:
                                walk(path, depth + 1)
                            if not complete:
                                return
                            continue
                        if path.suffix.lower() not in FORMATS | {".zip"}:
                            skip(relative, unsupported_reason(path.suffix.lower()))
                            continue
                        matches = known.get(_path_key(str(path)), [])
                        if len(matches) > 1 or any(r["deleted"] for r in matches):
                            skip(relative, "restricted")
                            continue
                        info = entry.stat(follow_symlinks=False)
                        if not stat.S_ISREG(info.st_mode):
                            skip(relative, "unsupported")
                        elif info.st_size > settings.max_file_bytes:
                            skip(relative, "size_limit")
                        elif len(files) >= MAX_FILES:
                            complete = False
                            return
                        else:
                            files.append(
                                {
                                    "name": relative,
                                    "size_bytes": info.st_size,
                                    "format": path.suffix[1:].lower(),
                                }
                            )
                    except (OSError, ValueError):
                        skip(relative, "unavailable")
        except OSError:
            skip(directory.relative_to(root).as_posix(), "unavailable")

    walk(root, 0)
    files.sort(key=lambda item: _path_key(item["name"]))
    return dict(
        files=files,
        complete=complete,
        total_bytes=sum(item["size_bytes"] for item in files),
        visited=visited,
        skipped=skipped,
        skipped_counts=dict(reasons),
    )
