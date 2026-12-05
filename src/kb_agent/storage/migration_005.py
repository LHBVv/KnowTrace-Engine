"""005: local ZIP sources, frozen import generations and current member visibility."""

STATEMENTS = (
    """CREATE TABLE archive_sources (
        source_id TEXT PRIMARY KEY REFERENCES sources(source_id),
        generation TEXT NOT NULL,
        version_json TEXT NOT NULL
    )""",
    """CREATE TABLE archive_jobs (
        job_id TEXT PRIMARY KEY REFERENCES import_jobs(job_id),
        source_id TEXT NOT NULL REFERENCES archive_sources(source_id),
        generation TEXT NOT NULL,
        version_json TEXT NOT NULL,
        payloads_json TEXT
    )""",
    """CREATE TABLE archive_members (
        doc_id TEXT PRIMARY KEY REFERENCES documents(doc_id),
        active INTEGER NOT NULL DEFAULT 0 CHECK(active IN (0,1))
    )""",
)
