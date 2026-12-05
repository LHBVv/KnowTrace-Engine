"""009: counts of content a successful parse skipped, kept with the published version.

A version published before this migration has no row: its skips are unknown, not none.
"""

STATEMENTS = (
    """CREATE TABLE version_skips (
        doc_id TEXT NOT NULL,
        revision INTEGER NOT NULL,
        counts_json TEXT NOT NULL,
        PRIMARY KEY (doc_id, revision),
        FOREIGN KEY (doc_id, revision) REFERENCES version_contents(doc_id, revision)
    )""",
)
