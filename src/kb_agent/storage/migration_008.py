"""008: user-entered project names, separate from source text and retrieval."""

STATEMENTS = ("ALTER TABLE document_metadata ADD COLUMN project_name TEXT NOT NULL DEFAULT ''",)
