"""001: source identities, document metadata and immutable processing versions.

Statements are run individually inside the migration runner's transaction.
Do not use executescript: it can commit the caller's transaction implicitly.
"""

STATEMENTS = (
    """CREATE TABLE schema_version (
        version INTEGER PRIMARY KEY CHECK (version > 0),
        applied_at TEXT NOT NULL
    )""",
    """CREATE TABLE sources (
        source_id TEXT PRIMARY KEY NOT NULL,
        root_path TEXT NOT NULL,
        root_key TEXT NOT NULL UNIQUE,
        source_type TEXT NOT NULL DEFAULT 'local' CHECK (source_type = 'local')
    )""",
    """CREATE TABLE documents (
        doc_id TEXT PRIMARY KEY NOT NULL,
        source_id TEXT NOT NULL REFERENCES sources(source_id),
        relative_path TEXT NOT NULL,
        path_key TEXT NOT NULL,
        authorization TEXT NOT NULL DEFAULT 'pending'
            CHECK (authorization IN ('denied', 'pending', 'allowed')),
        processing_state TEXT NOT NULL DEFAULT 'pending'
            CHECK (processing_state IN (
                'pending', 'succeeded', 'retryable_failed', 'permanent_failed', 'skipped'
            )),
        current_revision INTEGER NOT NULL DEFAULT 0 CHECK (current_revision >= 0),
        error_code TEXT,
        UNIQUE (source_id, path_key)
    )""",
    """CREATE TABLE document_versions (
        doc_id TEXT NOT NULL REFERENCES documents(doc_id),
        revision INTEGER NOT NULL CHECK (revision > 0),
        content_sha256 TEXT NOT NULL CHECK (
            length(content_sha256) = 64 AND content_sha256 NOT GLOB '*[^0-9a-f]*'
        ),
        parser_version TEXT NOT NULL CHECK (length(parser_version) > 0),
        chunker_version TEXT NOT NULL CHECK (length(chunker_version) > 0),
        embedding_version TEXT NOT NULL CHECK (length(embedding_version) > 0),
        PRIMARY KEY (doc_id, revision)
    )""",
    "CREATE INDEX document_versions_hash ON document_versions(content_sha256)",
)
