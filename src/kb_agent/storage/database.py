"""Explicit SQLite initialization and transactional, backed-up schema upgrades."""

import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import wraps
from pathlib import Path
from uuid import uuid4

from kb_agent.config import local_path
from kb_agent.storage.migration_001 import STATEMENTS as INITIAL_SCHEMA
from kb_agent.storage.migration_002 import STATEMENTS as CORPUS_SCHEMA
from kb_agent.storage.migration_003 import STATEMENTS as IMPORT_SCHEMA
from kb_agent.storage.migration_004 import STATEMENTS as IMPORT_PROGRESS_SCHEMA
from kb_agent.storage.migration_005 import STATEMENTS as ARCHIVE_SCHEMA
from kb_agent.storage.migration_006 import STATEMENTS as MAINTENANCE_SCHEMA
from kb_agent.storage.migration_007 import STATEMENTS as CONVERSATION_SCHEMA
from kb_agent.storage.migration_008 import STATEMENTS as PROJECT_METADATA_SCHEMA
from kb_agent.storage.migration_009 import STATEMENTS as SKIPPED_CONTENT_SCHEMA

MIGRATIONS = (
    (1, INITIAL_SCHEMA),
    (2, CORPUS_SCHEMA),
    (3, IMPORT_SCHEMA),
    (4, IMPORT_PROGRESS_SCHEMA),
    (5, ARCHIVE_SCHEMA),
    (6, MAINTENANCE_SCHEMA),
    (7, CONVERSATION_SCHEMA),
    (8, PROJECT_METADATA_SCHEMA),
    (9, SKIPPED_CONTENT_SCHEMA),
)


class StorageError(ValueError):
    """Stable error codes only; no paths, SQL values, or source content."""

    def __init__(self, code):
        self.code = code
        super().__init__(f"本机元数据操作失败（{code}）")


def storage_errors(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except (sqlite3.Error, UnicodeError):
            raise StorageError("STORAGE_FAILED") from None

    return wrapped


def checked_local_path(path):
    try:
        path = local_path(path, Path.cwd())
        if any(p.is_symlink() or p.is_junction() for p in (path, *path.parents)):
            raise ValueError
        return path
    except (OSError, ValueError):
        raise StorageError("STORAGE_PATH_INVALID") from None


@contextmanager
def transaction(connection, *, write=True):
    savepoint = "nested_" + uuid4().hex if connection.in_transaction else None
    try:
        connection.execute(
            f"SAVEPOINT {savepoint}" if savepoint else "BEGIN IMMEDIATE" if write else "BEGIN"
        )
        yield
        if savepoint:
            connection.execute(f"RELEASE SAVEPOINT {savepoint}")
        else:
            connection.commit()
    except BaseException as exc:
        if connection.in_transaction:
            if savepoint:
                connection.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
                connection.execute(f"RELEASE SAVEPOINT {savepoint}")
            else:
                connection.rollback()
        if isinstance(exc, sqlite3.IntegrityError):
            raise StorageError("STORAGE_CONFLICT") from None
        if isinstance(exc, (sqlite3.Error, UnicodeError)):
            raise StorageError("STORAGE_FAILED") from None
        raise


def schema_version(connection):
    if hasattr(connection, "table_names"):  # PostgreSQL lists its own (#46)
        tables = connection.table_names()
    else:
        tables = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
            if not row[0].startswith("sqlite_")
        }
    if not tables:
        return 0
    if "schema_version" not in tables:
        raise StorageError("STORAGE_SCHEMA_INVALID")
    versions = [
        row[0] for row in connection.execute("SELECT version FROM schema_version ORDER BY version")
    ]
    if not versions or any(type(v) is not int for v in versions):
        raise StorageError("STORAGE_SCHEMA_INVALID")
    if versions[-1] > MIGRATIONS[-1][0]:
        raise StorageError("STORAGE_SCHEMA_NEWER")
    if versions != list(range(1, versions[-1] + 1)):
        raise StorageError("STORAGE_SCHEMA_INVALID")
    return versions[-1]


def _backup(path, version):
    directory = checked_local_path(path.parent / "backups")
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"metadata-v{version}-{uuid4().hex}.sqlite3"
    # Reserve an owned destination; never replace an earlier backup.
    with target.open("xb"):
        pass
    try:
        # The caller holds a RESERVED writer lock. A separate reader can back up
        # the last committed database; backing up the writer itself can hang.
        reader = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=5)
        try:
            writer = sqlite3.connect(target)
            try:
                reader.backup(writer)
                if writer.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                    raise StorageError("STORAGE_BACKUP_FAILED")
            finally:
                writer.close()
        finally:
            reader.close()
    except BaseException as exc:
        target.unlink(missing_ok=True)
        if not isinstance(exc, Exception):
            raise
        raise StorageError("STORAGE_BACKUP_FAILED") from None


def open_database(data_dir, *, initialize=False):
    """All catalog files live under the explicit data directory's storage/.

    Normal opens never create or upgrade a database. Initialization is explicit;
    a future application startup integration must opt into it deliberately.
    """
    from kb_agent.storage.postgres import open_catalog, read_binding

    binding = read_binding(data_dir)
    if binding is not None:
        if initialize:  # The import locks stay files of the library's directory.
            checked_local_path(data_dir).joinpath("storage").mkdir(parents=True, exist_ok=True)
        return open_catalog(binding, initialize=initialize)
    path = checked_local_path(checked_local_path(data_dir) / "storage" / "metadata.sqlite3")
    connection = None
    try:
        if initialize:
            path.parent.mkdir(parents=True, exist_ok=True)
        elif not path.is_file():
            raise StorageError("STORAGE_NOT_INITIALIZED")
        for suffix in ("-journal", "-wal", "-shm"):
            checked_local_path(path.with_name(path.name + suffix))
        connection = sqlite3.connect(
            path.as_uri() + ("?mode=rwc" if initialize else "?mode=rw"),
            uri=True,
            timeout=5,
            isolation_level=None,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        # Serialize migrations with other writers before inspecting the version.
        with transaction(connection):
            current = schema_version(connection)
            if current != MIGRATIONS[-1][0] and not initialize:
                raise StorageError("STORAGE_MIGRATION_REQUIRED")
            if current and current < MIGRATIONS[-1][0]:
                _backup(path, current)
            for version, statements in MIGRATIONS:
                if version > current:
                    for statement in statements:
                        connection.execute(statement)
                    connection.execute(
                        "INSERT INTO schema_version VALUES (?, ?)",
                        (version, datetime.now(UTC).isoformat()),
                    )
        return connection
    except BaseException as exc:
        if connection is not None:
            connection.close()
        if isinstance(exc, (OSError, ValueError, sqlite3.Error)) and not isinstance(
            exc, StorageError
        ):
            raise StorageError("STORAGE_FAILED") from None
        raise
