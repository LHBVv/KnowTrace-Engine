"""Copy a local library into PostgreSQL without touching it (#46).

Usage: python -X utf8 scripts/migrate_to_postgres.py --source <data dir> --target <new data dir>

The source library is only read. Every metadata row is copied as it is, so document identities
and the corpus identity stay the same; the vectors of the published generation go across as
stored and the keyword tables with them, so nothing is embedded again. The copy counts only if
both seals (every vector, every posting) and the corpus descriptor match the source. The target
directory then holds nothing but the binding: the library lives in the schema it names.
"""

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kb_agent.retrieval import pg_index  # noqa: E402
from kb_agent.retrieval.persistent import (  # noqa: E402
    COLLECTION,
    _hash,
    _json,
    local_chroma_client,
)
from kb_agent.storage import postgres  # noqa: E402
from kb_agent.storage.corpus import read_descriptor  # noqa: E402
from kb_agent.storage.database import StorageError, open_database, transaction  # noqa: E402

# Parents before children.
TABLES = (
    "sources",
    "documents",
    "document_versions",
    "version_contents",
    "positions",
    "chunks",
    "import_jobs",
    "import_items",
    "archive_sources",
    "archive_jobs",
    "archive_members",
    "document_metadata",
    "maintenance_jobs",
    "feedback",
    "conversations",
    "conversation_turns",
    "version_skips",
)
VECTOR_BATCH = 512


def copy_table(source, target, table):
    rows = source.execute(f"SELECT * FROM {table} ORDER BY rowid")
    names = [column[0] for column in rows.description]
    columns = ", ".join(f'"{name}"' for name in names)
    count = 0
    with target.raw.cursor() as cursor:
        with cursor.copy(f"COPY {table} ({columns}) FROM STDIN") as copy:
            for row in rows:
                copy.write_row(tuple(row))
                count += 1
    return count


def copy_metadata(source, target):
    counts = {}
    with transaction(target):
        for table in TABLES:
            counts[table] = copy_table(source, target, table)
        target.execute(
            "SELECT setval(pg_get_serial_sequence('conversation_turns', 'sequence'), "
            "greatest((SELECT max(sequence) FROM conversation_turns), 1))"
        )
    return counts


def references(data_dir, corpus_id):
    """Published local generations of this corpus."""
    directory = Path(data_dir) / "storage" / "indexes"
    found = []
    for path in sorted((directory / "refs").glob("*.json")):
        reference = json.loads(path.read_text(encoding="utf-8"))
        if reference["spec"]["corpus_id"] == corpus_id:
            found.append((reference, directory / "generations" / reference["generation"]))
    return found


def copy_vectors(target, generation, directory, chunk_ids):
    client = local_chroma_client(directory / "chroma")
    try:
        collection = client.get_collection(COLLECTION, embedding_function=None)
        ordered = sorted(chunk_ids)
        for offset in range(0, len(ordered), VECTOR_BATCH):
            batch = ordered[offset : offset + VECTOR_BATCH]
            result = collection.get(ids=batch, include=["embeddings"])
            vectors = [[float(value) for value in vector] for vector in result["embeddings"]]
            pg_index.PgIndexStore._add(target, generation, result["ids"], vectors)
    finally:
        close = getattr(client, "close", None)
        if close is not None:
            close()


def copy_keyword(target, generation, directory):
    _, documents, postings = pg_index._tables(generation)
    source = sqlite3.connect(f"{(directory / 'keyword.sqlite3').as_uri()}?mode=ro", uri=True)
    try:
        with target.raw.cursor() as cursor:
            with cursor.copy(f"COPY {documents} (chunk_id, length) FROM STDIN") as copy:
                for row in source.execute("SELECT chunk_id, length FROM documents"):
                    copy.write_row(row)
            with cursor.copy(f"COPY {postings} (term, chunk_id, tf) FROM STDIN") as copy:
                for row in source.execute("SELECT term, chunk_id, tf FROM postings"):
                    copy.write_row(row)
        return source.execute("SELECT seal FROM manifest").fetchone()[0]
    finally:
        source.close()


def copy_generation(target, reference, directory):
    spec = reference["spec"]
    generation = uuid4().hex
    pg_index.PgIndexStore._create(target, generation, spec)
    keyword_seal = copy_keyword(target, generation, directory)
    _, documents, _ = pg_index._tables(generation)
    chunk_ids = [row[0] for row in target.execute(f"SELECT chunk_id FROM {documents}")]
    copy_vectors(target, generation, directory, chunk_ids)
    pg_index.PgIndexStore._publish(target, generation, spec)
    row = target.execute(
        "SELECT vector_seal, keyword_seal FROM index_refs WHERE spec_hash = ?", (_hash(spec),)
    ).fetchone()
    if row["vector_seal"] != reference["vector_seal"] or row["keyword_seal"] != keyword_seal:
        raise StorageError("INDEX_CONTENT_INVALID")
    return len(chunk_ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--schema", help="default: derived from the target directory")
    parser.add_argument("--dsn-env", default=postgres.DEFAULT_DSN_ENV)
    args = parser.parse_args()
    if postgres.read_binding(args.source) is not None:
        parser.error("the source library is already on PostgreSQL")
    binding = postgres.write_binding(args.target, args.schema, args.dsn_env)
    source = open_database(args.source)
    target = postgres.open_catalog(binding, initialize=True)
    try:
        if target.execute("SELECT count(*) FROM documents").fetchone()[0]:
            parser.error("the target schema already holds a library")
        counts = copy_metadata(source, target)
        before = read_descriptor(SimpleNamespace(_connection=source))
        after = read_descriptor(SimpleNamespace(_connection=target))
        if _json(before) != _json(after):
            raise StorageError("DOCUMENT_CONTENT_INVALID")
        pg_index.prepare(target)
        found = references(args.source, before["corpus_id"])
        if not found:
            raise StorageError("INDEX_NOT_BUILT")
        vectors = [copy_generation(target, reference, path) for reference, path in found]
        print(json.dumps(dict(corpus_id=before["corpus_id"], rows=counts, vectors=vectors)))
        return 0
    finally:
        source.close()
        target.close()


if __name__ == "__main__":
    sys.exit(main())
