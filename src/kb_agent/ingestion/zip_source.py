"""Bounded ZIP metadata and explicitly selected member reads; never extractall."""

import hashlib
import os
import stat
import struct
import time
from contextlib import contextmanager
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile

from kb_agent.ingestion.folder_scan import FORMATS, excluded, scan_options, unsupported_reason
from kb_agent.ingestion.import_source import ImportFailure, source_stream
from kb_agent.ingestion.paths import checked_source
from kb_agent.storage.catalog import _path_key, _relative_path

MAX_MEMBERS = 1000
MAX_DIRECTORY = 4 * 1024 * 1024
MAX_EXPANDED = 512 * 1024 * 1024
MAX_RATIO = 200
MAX_SECONDS = 60
NESTED = {".zip", ".rar", ".7z", ".tar", ".gz", ".bz2", ".xz"}


def fail(code="IMPORT_ARCHIVE_INVALID"):
    raise ImportFailure(code, "permanent_failed")


def _stamp(info):
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]


def _directory(stream, size):
    """Check limits BEFORE ZipFile allocates its full central-directory object list."""
    stream.seek(max(0, size - 65557))
    tail = stream.read(65557)
    index = tail.rfind(b"PK\x05\x06")
    if index < 0 or len(tail) - index < 22:
        fail()
    _, disk, start_disk, count_disk, count, length, offset, comment = struct.unpack(
        "<4s4H2LH", tail[index : index + 22]
    )
    end = size - len(tail) + index
    if (
        disk
        or start_disk
        or count_disk != count
        or count == 65535
        or offset == 0xFFFFFFFF
        or length == 0xFFFFFFFF
    ):
        fail("IMPORT_ARCHIVE_UNSUPPORTED")
    if index + 22 + comment != len(tail) or offset + length != end:
        fail()
    if end >= 20:
        stream.seek(end - 20)
        if stream.read(4) == b"PK\x06\x07":
            # ZipFile follows this even without EOCD sentinels, including inside
            # an entry comment; it could override the validated directory bounds.
            fail("IMPORT_ARCHIVE_UNSUPPORTED")
    if count > MAX_MEMBERS or length > MAX_DIRECTORY:
        fail("IMPORT_ARCHIVE_LIMIT")
    stream.seek(offset)
    raw = stream.read(length)
    if len(raw) != length:
        fail()
    cursor, names = 0, []
    while cursor < length:
        if len(names) >= MAX_MEMBERS or cursor + 46 > length:
            fail("IMPORT_ARCHIVE_LIMIT")
        fields = struct.unpack("<4s6H3L5H2L", raw[cursor : cursor + 46])
        if fields[0] != b"PK\x01\x02" or fields[13]:
            fail()
        name_size, extra_size, comment_size = fields[10:13]
        stop = cursor + 46 + name_size + extra_size + comment_size
        if stop > length:
            fail()
        encoded = raw[cursor + 46 : cursor + 46 + name_size]
        if b"\x00" in encoded or b"\\" in encoded:
            fail("IMPORT_ARCHIVE_PATH_INVALID")
        try:
            name = encoded.decode("utf-8" if fields[3] & 0x800 else "cp437")
        except UnicodeError:
            fail("IMPORT_ARCHIVE_PATH_INVALID")
        extra = raw[cursor + 46 + name_size : cursor + 46 + name_size + extra_size]
        while extra:
            if len(extra) < 4:
                fail()
            kind, amount = struct.unpack("<HH", extra[:4])
            if amount + 4 > len(extra):
                fail()
            if kind in {1, 0x7075}:  # ZIP64 / alternative Unicode identity, unsupported in v1.
                fail("IMPORT_ARCHIVE_UNSUPPORTED")
            extra = extra[amount + 4 :]
        names.append(name)
        cursor = stop
    if len(names) != count:
        fail()
    return names, offset, hashlib.sha256(raw + tail[index:]).hexdigest()


@contextmanager
def open_archive(path, settings, version=None):
    try:
        path = checked_source(path)
        if path.suffix.lower() != ".zip":
            fail("IMPORT_ARCHIVE_UNSUPPORTED")
        with source_stream(path) as stream:
            before = os.fstat(stream.fileno())
            if before.st_size > settings.max_file_bytes:
                fail("IMPORT_ARCHIVE_LIMIT")
            names, central, digest = _directory(stream, before.st_size)
            identity = {"stamp": _stamp(before), "directory_sha256": digest}
            if version is not None and identity != version:
                fail("IMPORT_ARCHIVE_CHANGED")
            with ZipFile(stream) as archive:
                infos = archive.infolist()
                if len(infos) != len(names):
                    fail()
                members, seen, offsets = {}, {}, set()
                for name, info in zip(names, infos, strict=True):
                    if name != info.filename or name != info.orig_filename or len(name) > 512:
                        fail("IMPORT_ARCHIVE_PATH_INVALID")
                    try:
                        relative = _relative_path(name[:-1] if info.is_dir() else name)
                    except ValueError:
                        fail("IMPORT_ARCHIVE_PATH_INVALID")
                    if len(relative.split("/")) > 20:
                        fail("IMPORT_ARCHIVE_LIMIT")
                    key = _path_key(relative)
                    if info.is_dir() and stat.S_IFMT(info.external_attr >> 16) not in {
                        0,
                        stat.S_IFDIR,
                    }:
                        fail("IMPORT_ARCHIVE_PATH_INVALID")
                    if (
                        key in seen
                        or info.header_offset in offsets
                        or not 0 <= info.header_offset < central
                    ):
                        fail("IMPORT_ARCHIVE_PATH_INVALID")
                    seen[key] = info.is_dir()
                    offsets.add(info.header_offset)
                    if not info.is_dir():
                        members[key] = info
                if offsets and min(offsets) != 0:
                    fail("IMPORT_ARCHIVE_UNSUPPORTED")  # No self-extracting prefixes.
                for key in seen:
                    parts = key.split("/")
                    if any(seen.get("/".join(parts[:n])) is False for n in range(1, len(parts))):
                        fail("IMPORT_ARCHIVE_PATH_INVALID")
                yield archive, members, identity, stream
            if (
                _stamp(os.fstat(stream.fileno())) != identity["stamp"]
                or _stamp(path.stat()) != identity["stamp"]
            ):
                fail("IMPORT_ARCHIVE_CHANGED")
    except ImportFailure:
        raise
    except (BadZipFile, OSError, ValueError, UnicodeError, EOFError, NotImplementedError):
        fail()


def member_reason(name, info, settings):
    if any(
        part.casefold() == ".env" or part.casefold().startswith(".env.")
        for part in Path(name).parts
    ):
        return "restricted"
    mode = stat.S_IFMT(info.external_attr >> 16)
    if mode not in {0, stat.S_IFREG}:
        return "archive_link"
    if info.flag_bits & (1 | 0x40 | 0x2000):
        return "encrypted"
    if info.flag_bits & ~(0x800 | 0x8 | 0x6):
        return "compression"
    suffix = Path(name).suffix.lower()
    if suffix in NESTED:
        return "nested_archive"
    if suffix not in FORMATS:
        return unsupported_reason(suffix)
    if info.compress_type not in {ZIP_STORED, ZIP_DEFLATED}:
        return "compression"
    if (
        info.file_size > settings.max_file_bytes
        or info.file_size > max(1, info.compress_size) * MAX_RATIO
    ):
        return "size_limit"
    return None


def _member(members, name):
    return members.get(_path_key(name))


def preview_zip(path, *, settings, exclude_patterns, removed=()):
    patterns = scan_options(True, exclude_patterns)
    deadline = time.monotonic() + MAX_SECONDS
    files, skipped, counts = [], [], {}
    total = 0
    with open_archive(path, settings) as (_, members, version, _):
        for info in members.values():
            name = info.filename
            if time.monotonic() > deadline:
                fail("IMPORT_ARCHIVE_LIMIT")
            parts = name.split("/")
            reason = (
                "excluded"
                if any(excluded("/".join(parts[:n]), patterns) for n in range(1, len(parts) + 1))
                else None
            )
            if reason is None and (_path_key(name) in removed):
                reason = "restricted"
            reason = reason or member_reason(name, info, settings)
            if reason:
                counts[reason] = counts.get(reason, 0) + 1
                if len(skipped) < 100:
                    skipped.append(dict(name=name, reason=reason))
            else:
                total += info.file_size
                if total > MAX_EXPANDED:
                    fail("IMPORT_ARCHIVE_LIMIT")
                files.append(
                    dict(name=name, format=Path(name).suffix[1:].lower(), size_bytes=info.file_size)
                )
    files.sort(key=lambda item: _path_key(item["name"]))
    return dict(
        files=files,
        version=version,
        complete=True,
        total_bytes=total,
        skipped=skipped,
        skipped_counts=counts,
    )


def _payload_digest(archive, stream, info, deadline):
    # ZipFile.open validates the local name/header and overlapping ranges, but does
    # not decompress until read(). Hash only this confirmed member's compressed bytes.
    stream.seek(info.header_offset)
    header = stream.read(30)
    if len(header) != 30 or header[:4] != b"PK\x03\x04":
        fail()
    flags, method = struct.unpack("<HH", header[6:10])
    if flags != info.flag_bits or method != info.compress_type or flags & ~(0x800 | 0x8 | 0x6):
        fail()
    name_size, extra_size = struct.unpack("<HH", header[26:30])
    stream.seek(info.header_offset + 30 + name_size)
    extra = stream.read(extra_size)
    while extra:
        if len(extra) < 4:
            fail()
        kind, amount = struct.unpack("<HH", extra[:4])
        if amount + 4 > len(extra):
            fail()
        if kind in {1, 0x7075}:
            fail("IMPORT_ARCHIVE_UNSUPPORTED")
        extra = extra[amount + 4 :]
    with archive.open(info):
        pass
    stream.seek(info.header_offset + 30 + name_size + extra_size)
    remaining, digest = info.compress_size, hashlib.sha256()
    while remaining:
        if time.monotonic() > deadline:
            fail("IMPORT_ARCHIVE_LIMIT")
        block = stream.read(min(1024 * 1024, remaining))
        if not block:
            fail()
        remaining -= len(block)
        digest.update(block)
    return digest.hexdigest()


def selected_payloads(path, names, *, settings, version):
    """After confirmation, freeze selected payloads so CRC/time spoofing cannot mix runs."""
    deadline, total, result = time.monotonic() + MAX_SECONDS, 0, {}
    with open_archive(path, settings, version) as (archive, members, _, stream):
        for name in names:
            info = _member(members, name)
            if info is None or member_reason(name, info, settings):
                fail("IMPORT_ARCHIVE_CHANGED")
            total += info.file_size
            if total > MAX_EXPANDED:
                fail("IMPORT_ARCHIVE_LIMIT")
            result[name] = _payload_digest(archive, stream, info, deadline)
    return result


def extract_member(spec, destination, *, settings):
    path, name = Path(spec["path"]), spec["member"]
    deadline = time.monotonic() + MAX_SECONDS
    with open_archive(path, settings, spec["version"]) as (archive, members, _, stream):
        info = _member(members, name)
        if info is None or member_reason(name, info, settings):
            fail("IMPORT_ARCHIVE_CHANGED")
        if _payload_digest(archive, stream, info, deadline) != spec["payload_sha256"]:
            fail("IMPORT_ARCHIVE_CHANGED")
        total = 0
        try:
            with archive.open(info) as source, destination.open("xb") as target:
                while block := source.read(1024 * 1024):
                    total += len(block)
                    if (
                        total > min(info.file_size, settings.max_file_bytes)
                        or time.monotonic() > deadline
                    ):
                        fail("IMPORT_ARCHIVE_LIMIT")
                    target.write(block)
        except (BadZipFile, OSError, EOFError):
            fail()
        if total != info.file_size:
            fail()
