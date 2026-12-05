"""Test-wide setup: ocr = "auto" (the default since #34) reads as "off" in every test that
does not ask for the real resolution, so a machine with the ocr extra installed runs the
suite as CI does. Tests that exercise OCR set ocr = "rapidocr" explicitly."""

import hashlib
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.ingestion import ocr  # noqa: E402


@pytest.fixture(autouse=True)
def _auto_ocr_reads_off(monkeypatch, request):
    if "real_auto_ocr" not in request.fixturenames:
        monkeypatch.setattr(ocr, "_auto", lambda: "off")


@pytest.fixture
def real_auto_ocr():
    """Resolve ocr = "auto" as the engine would, by what is installed."""
    ocr._auto.cache_clear()
    yield
    ocr._auto.cache_clear()


if os.environ.get("KNOWTRACE_TEST_BACKEND") == "postgres":
    # The storage tests again on PostgreSQL (#46): any data directory without a SQLite file of
    # its own reads as bound to a schema of its own.
    from kb_agent.storage import postgres  # noqa: E402

    DSN_ENV = "KNOWTRACE_TEST_DATABASE_URL"
    _read_binding = postgres.read_binding

    def _bound(data_dir):
        binding = _read_binding(data_dir)
        if binding is not None:
            return binding
        path = postgres.binding_path(data_dir).with_name("metadata.sqlite3")
        if path.exists():
            return None
        digest = hashlib.sha256(str(Path(data_dir).absolute()).encode()).hexdigest()[:24]
        return dict(backend="postgres", schema=f"kt_t_{digest}", dsn_env=DSN_ENV)

    @pytest.fixture(autouse=True)
    def _postgres_backend(monkeypatch):
        monkeypatch.setattr(postgres, "read_binding", _bound)

    # These test SQLite itself (its file, triggers, PRAGMA and upgrade backups) or a child process
    # that does not see this fixture. test_postgres_*.py cover the same promises on PostgreSQL.
    SQLITE_ONLY = {
        "test_interrupted_initialization_closes_connection",
        "test_partial_version_write_rolls_back",
        "test_upgrade_backs_up_data_and_is_idempotent",
        "test_failed_migration_rolls_back_ddl_and_preserves_original_version",
        "test_failed_backup_prevents_migration",
        "test_newer_schema_is_refused_without_changes",
        "test_read_view_keeps_descriptor_and_content_consistent_during_concurrent_update",
        "test_membership_queries_share_the_read_transaction_snapshot",
        "test_default_factory_never_initializes_or_migrates_metadata",
        "test_persisted_content_reopens_and_is_readable_in_another_process",
        "test_failure_after_position_insert_rolls_back_complete_publication",
        "test_single_read_transaction_does_not_mix_concurrent_publications",
        "test_actual_schema_one_upgrade_keeps_metadata_and_creates_snapshot_tables",
        "test_schema_three_upgrade_preserves_failed_job",
        "test_schema_two_upgrade_preserves_content_and_creates_job_tables",
        "test_os_lock_and_crashed_running_task_can_be_recovered",
        "test_native_and_python_parser_output_is_silenced_by_real_cli",
        "test_developer_cli_create_status_help_and_invalid_args_have_safe_output",
        "test_descriptor_matches_snapshot_without_reading_positions",
        "test_schema4_upgrade_preserves_ordinary_corpus_identity_and_backs_up",
        "test_upgrade_keeps_corpus_identity_and_leaves_older_versions_unknown",
        "test_project_upgrade_preserves_metadata_and_backs_up_old_schema",
    }

    def pytest_collection_modifyitems(items):
        skip = pytest.mark.skip(reason="SQLite only")
        for item in items:
            if item.originalname in SQLITE_ONLY:
                item.add_marker(skip)

    def pytest_sessionfinish(session):
        connection = postgres.connect(dict(schema="public", dsn_env=DSN_ENV))
        rows = connection.execute(
            "SELECT schema_name FROM information_schema.schemata WHERE schema_name LIKE 'kt_t_%'"
        ).fetchall()
        for (schema,) in rows:
            connection.execute(f'DROP SCHEMA "{schema}" CASCADE')
        connection.close()
