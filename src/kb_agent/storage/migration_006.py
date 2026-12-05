"""006: document lifecycle, business metadata and durable maintenance/feedback."""

STATEMENTS = (
    "ALTER TABLE import_jobs ADD COLUMN coverage_json TEXT",
    "ALTER TABLE documents ADD COLUMN deleted INTEGER NOT NULL DEFAULT 0 CHECK(deleted IN (0,1))",
    """CREATE TABLE document_metadata (
        doc_id TEXT PRIMARY KEY REFERENCES documents(doc_id),
        report_type TEXT NOT NULL DEFAULT '', project_stage TEXT NOT NULL DEFAULT '',
        document_date TEXT NOT NULL DEFAULT '', business_version TEXT NOT NULL DEFAULT ''
    )""",
    """CREATE TABLE maintenance_jobs (
        job_id TEXT PRIMARY KEY, action TEXT NOT NULL, params_json TEXT NOT NULL,
        state TEXT NOT NULL, phase TEXT NOT NULL DEFAULT 'pending',
        created_at REAL NOT NULL, error_code TEXT, result_json TEXT
    )""",
    """CREATE TABLE feedback (
        feedback_id TEXT PRIMARY KEY, run_id TEXT NOT NULL UNIQUE,
        rating TEXT NOT NULL CHECK(rating IN ('up','down')), note TEXT NOT NULL,
        updated_at REAL NOT NULL
    )""",
)
