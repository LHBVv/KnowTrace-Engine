"""004: content-free import timing and index progress."""

STATEMENTS = (
    "ALTER TABLE import_jobs ADD COLUMN progress_json TEXT",
    "ALTER TABLE import_jobs ADD COLUMN started_at REAL",
    "ALTER TABLE import_jobs ADD COLUMN finished_at REAL",
)
