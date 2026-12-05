"""002: immutable document content and atomic publication markers."""

STATEMENTS = (
    """CREATE TABLE version_contents (
        doc_id TEXT NOT NULL,
        revision INTEGER NOT NULL,
        content_digest TEXT NOT NULL,
        PRIMARY KEY (doc_id, revision),
        FOREIGN KEY (doc_id, revision) REFERENCES document_versions(doc_id, revision)
    )""",
    """CREATE TABLE positions (
        position_id TEXT PRIMARY KEY NOT NULL,
        doc_id TEXT NOT NULL,
        revision INTEGER NOT NULL,
        ordinal INTEGER NOT NULL CHECK (ordinal > 0),
        location TEXT NOT NULL,
        text TEXT NOT NULL,
        context_prefix TEXT NOT NULL,
        metadata_json TEXT NOT NULL,
        UNIQUE (doc_id, revision, location),
        UNIQUE (doc_id, revision, ordinal),
        FOREIGN KEY (doc_id, revision) REFERENCES version_contents(doc_id, revision)
    )""",
    """CREATE TABLE chunks (
        chunk_id TEXT PRIMARY KEY NOT NULL,
        position_id TEXT NOT NULL REFERENCES positions(position_id),
        ordinal INTEGER NOT NULL CHECK (ordinal > 0),
        text TEXT NOT NULL,
        token_count INTEGER CHECK (token_count IS NULL OR token_count > 0),
        UNIQUE (position_id, ordinal)
    )""",
)
