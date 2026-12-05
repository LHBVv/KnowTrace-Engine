"""003: resumable explicit-file imports; source content stays in corpus tables."""

STATEMENTS = (
    """CREATE TABLE import_jobs (
        job_id TEXT PRIMARY KEY NOT NULL,
        spec_json TEXT NOT NULL,
        state TEXT NOT NULL CHECK(state IN ('queued', 'running', 'indexing', 'retryable_failed', 'succeeded', 'completed_with_errors')),
        attempts INTEGER NOT NULL DEFAULT 0 CHECK(attempts >= 0),
        run_token TEXT,
        error_code TEXT,
        corpus_id TEXT
    )""",
    """CREATE TABLE import_items (
        job_id TEXT NOT NULL REFERENCES import_jobs(job_id),
        ordinal INTEGER NOT NULL CHECK(ordinal > 0),
        doc_id TEXT NOT NULL REFERENCES documents(doc_id),
        source_id TEXT NOT NULL,
        root_path TEXT NOT NULL,
        relative_path TEXT NOT NULL,
        base_revision INTEGER NOT NULL CHECK(base_revision >= 0),
        target_revision INTEGER,
        content_sha256 TEXT,
        state TEXT NOT NULL CHECK(state IN ('pending', 'running', 'succeeded', 'skipped', 'retryable_failed', 'permanent_failed')),
        stage TEXT NOT NULL,
        attempts INTEGER NOT NULL DEFAULT 0 CHECK(attempts >= 0),
        error_code TEXT,
        PRIMARY KEY(job_id, ordinal),
        UNIQUE(job_id, doc_id)
    )""",
)
