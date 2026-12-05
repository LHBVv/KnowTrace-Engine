"""Published retrieval generations in PostgreSQL: pgvector for dense search, tables for BM25 (#46).

The same contract as the local store: one generation holds a complete vector and keyword index,
and a row in ``index_refs`` publishes it in one transaction, so a failed build leaves the previous
generation in place. Dense search is exact, as the local default: ``embedding <=> query`` over the
generation's table, ties in chunk-ID order. Keyword search keeps the local scoring, on postings
read from the same database in the same order, so a score is the same number on both backends.
"""

import hashlib
import json
import re
import struct
import threading
import time
from collections import Counter
from uuid import uuid4

from kb_agent.retrieval.interfaces import RetrievalError, SearchHit, validate_query
from kb_agent.retrieval.keyword import KeywordHit, bm25, query_terms, tokens
from kb_agent.retrieval.persistent import _hash, _json, _spec, _vectors, embed_chunks
from kb_agent.storage.database import StorageError, checked_local_path, transaction
from kb_agent.storage.postgres import connect, driver

GENERATION = re.compile(r"[0-9a-f]{32}")
KEEP_GENERATIONS = 2
SEAL_BATCH = 2048
REFS = """CREATE TABLE IF NOT EXISTS index_refs (
    spec_hash TEXT PRIMARY KEY, generation TEXT NOT NULL, spec_json TEXT NOT NULL,
    vector_seal TEXT NOT NULL, keyword_seal TEXT NOT NULL, published_at DOUBLE PRECISION NOT NULL
)"""
GENERATIONS = """CREATE TABLE IF NOT EXISTS index_generations (
    generation TEXT PRIMARY KEY, published_at DOUBLE PRECISION NOT NULL
)"""


def prepare(connection):
    connection.execute(REFS)
    connection.execute(GENERATIONS)


def _tables(generation):
    if not GENERATION.fullmatch(generation):
        raise StorageError("INDEX_MANIFEST_INVALID")
    return f"vec_{generation}", f"kwdoc_{generation}", f"kwpost_{generation}"


def vector_text(vector):
    """pgvector's input form; ``repr`` of a float32 value reads back as the same float32."""
    return "[" + ",".join(repr(float(value)) for value in vector) + "]"


def _unpack(data, dimensions):
    """pgvector's binary form: two 16-bit header fields, then big-endian float32 values."""
    return list(struct.unpack(f">{dimensions}f", bytes(data)[4:]))


def _keyword_seal(connection, documents, postings):
    digest = hashlib.sha256()
    for sql in (
        f"SELECT chunk_id, length FROM {documents} ORDER BY chunk_id",
        f"SELECT term, chunk_id, tf FROM {postings} ORDER BY term, chunk_id",
    ):
        for row in connection.execute(sql):
            digest.update(json.dumps(tuple(row), ensure_ascii=False).encode("utf-8") + b"\n")
    return digest.hexdigest()


def _vector_seal(connection, table, dimensions):
    """The local store's seal, over what the database holds, in sorted chunk-ID order."""
    digest = hashlib.sha256()
    last, count = "", 0
    while True:
        # A server-side bind: binary results, so the float32 values come back as stored.
        with driver().Cursor(connection.raw) as cursor:
            cursor.execute(
                f"SELECT chunk_id, embedding FROM {table} WHERE chunk_id > %s "
                "ORDER BY chunk_id LIMIT %s",
                (last, SEAL_BATCH),
                binary=True,
            )
            rows = cursor.fetchall()
        if not rows:
            return digest.hexdigest(), count
        for chunk_id, embedding in rows:
            vector = _unpack(embedding, dimensions)
            _vectors([vector], 1, dimensions)
            digest.update(chunk_id.encode("utf-8") + b"\0")
            digest.update(struct.pack(f"<{dimensions}f", *vector))
            last = chunk_id
            count += 1


class PgIndex:
    supports_within = True

    def __init__(self, connection, generation, embedder, spec, lengths, *, reused):
        self._connection = connection
        self._vectors, _, self._postings = _tables(generation)
        self._embedder, self._spec = embedder, spec
        self._lengths = lengths
        self._ids = set(lengths)
        self._average = sum(lengths.values()) / max(1, len(lengths))
        self._lock = threading.Lock()
        self._closed = False
        self.reused = reused

    @property
    def corpus_id(self):
        return self._spec["corpus_id"]

    def stored_vectors(self, chunk_ids):
        with self._lock, driver().Cursor(self._connection.raw) as cursor:
            cursor.execute(
                f"SELECT chunk_id, embedding FROM {self._vectors} WHERE chunk_id = ANY(%s)",
                (chunk_ids,),
                binary=True,
            )
            rows = dict(cursor.fetchall())
        dimensions = self._spec["embedding"]["dimensions"]
        return [_unpack(rows[chunk_id], dimensions) for chunk_id in chunk_ids]

    def search(self, query, top_k=5, *, within=None):
        if self._closed:
            raise RetrievalError("RETRIEVAL_CLOSED")
        validate_query(query, top_k)
        if len(query) > 1000:
            raise RetrievalError("QUESTION_TOO_LONG")
        if within is not None and not within <= self._ids:
            raise RetrievalError("RETRIEVAL_INVALID")
        allowed = self._ids if within is None else within
        if not allowed:
            return ()
        try:
            if self._embedder.fingerprint != self._spec["embedding"]:
                raise ValueError
            vector = self._embedder.encode_query(query.strip())
            _vectors([vector], 1, self._spec["embedding"]["dimensions"])
            count = min(top_k, len(allowed))
            limit = "" if within is None else "WHERE chunk_id = ANY(?) "
            sql = (
                f"SELECT chunk_id, embedding <=> CAST(? AS vector) AS distance FROM {self._vectors} "
                f"{limit}ORDER BY distance, chunk_id LIMIT ?"
            )
            text = vector_text(vector)
            values = (text, count) if within is None else (text, sorted(within), count)
            with self._lock:
                rows = self._connection.execute(sql, values).fetchall()
            if len(rows) != count or not {row[0] for row in rows} <= allowed:
                raise ValueError
            hits = []
            for chunk_id, distance in rows:
                if not -1e-5 <= distance <= 2.00001:
                    raise ValueError
                hits.append(SearchHit(chunk_id, min(2.0, max(0.0, float(distance)))))
            return tuple(hits)
        except RetrievalError:
            raise
        except Exception:
            raise RetrievalError("RETRIEVAL_FAILED") from None

    def keyword_search(self, query, top_k=5, *, within=None):
        if self._closed:
            raise RetrievalError("RETRIEVAL_CLOSED")
        if within is not None and not within <= self._ids:
            raise RetrievalError("RETRIEVAL_INVALID")
        terms = query_terms(query, top_k)
        if not terms or not self._average:
            return ()
        try:
            with self._lock:
                rows = self._connection.execute(
                    f"SELECT term, chunk_id, tf FROM {self._postings} WHERE term = ANY(?) "
                    "ORDER BY term, chunk_id",
                    (terms,),
                ).fetchall()
            scored = bm25(rows, self._lengths, self._average, within)
            return tuple(KeywordHit(chunk_id, score) for chunk_id, score in scored[:top_k])
        except RetrievalError:
            raise
        except Exception:
            raise RetrievalError("RETRIEVAL_FAILED") from None

    def close(self):
        self._closed = True
        self._connection.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class PgIndexStore:
    def __init__(self, data_dir, binding):
        # The vector cache stays a local file: derived data, keyed by exact text (see VectorCache).
        self.root = checked_local_path(checked_local_path(data_dir) / "storage" / "indexes")
        self._binding = binding
        self.progress = lambda phase, completed, total, reused: None

    def _connect(self):
        connection = connect(self._binding)
        try:
            prepare(connection)
            return connection
        except BaseException:
            connection.close()
            raise

    def open(self, repository, embedder):
        spec, chunks = _spec(repository, embedder.fingerprint)
        connection = self._connect()
        try:
            return self._open(connection, spec, chunks, embedder, reused=True)
        except BaseException:
            connection.close()
            raise

    def _open(self, connection, spec, chunks, embedder, *, reused):
        row = connection.execute(
            "SELECT generation, spec_json FROM index_refs WHERE spec_hash = ?", (_hash(spec),)
        ).fetchone()
        if row is None:
            raise StorageError("INDEX_NOT_BUILT")
        if json.loads(row["spec_json"]) != spec:
            raise StorageError("INDEX_MANIFEST_INVALID")
        vectors, documents, _ = _tables(row["generation"])
        lengths = dict(
            tuple(item) for item in connection.execute(f"SELECT chunk_id, length FROM {documents}")
        )
        (count,) = connection.execute(f"SELECT count(*) FROM {vectors}").fetchone()
        ids = {chunk["id"] for chunk in chunks}
        if set(lengths) != ids or count != len(ids):
            raise StorageError("INDEX_CONTENT_INVALID")
        return PgIndex(connection, row["generation"], embedder, spec, lengths, reused=reused)

    def build(self, repository, embedder, *, rebuild=False, reuse=None, preserve_corpus_id=None):
        reuse = not rebuild if reuse is None else reuse
        spec, chunks = _spec(repository, embedder.fingerprint)
        total = len(chunks)
        self.progress("opening", 0, total, 0)
        if not rebuild:
            try:
                index = self.open(repository, embedder)
            except StorageError as exc:
                if exc.code != "INDEX_NOT_BUILT":
                    raise  # Damaged ready data requires an explicit rebuild.
            else:
                self.progress("ready", total, total, total)
                return index
        connection = self._connect()
        generation = uuid4().hex
        try:
            self._create(connection, generation, spec)
            completed, reused = embed_chunks(
                spec,
                chunks,
                embedder,
                self.root,
                reuse,
                lambda ids, vectors: self._add(connection, generation, ids, vectors),
                self.progress,
            )
            self.progress("keyword", completed, total, reused)
            self._add_keyword(connection, generation, chunks)
            self.progress("validating", completed, total, reused)
            self._publish(connection, generation, spec)
            self.progress("publishing", completed, total, reused)
            self._retire(connection, preserve_corpus_id)
            index = self._open(connection, spec, chunks, embedder, reused=False)
            self.progress("ready", completed, total, reused)
            return index
        except BaseException as exc:
            self._drop(connection, generation)
            connection.close()
            if isinstance(exc, StorageError) or not isinstance(exc, Exception):
                raise
            raise StorageError("INDEX_BUILD_FAILED") from None

    @staticmethod
    def _create(connection, generation, spec):
        vectors, documents, postings = _tables(generation)
        dimensions = spec["embedding"]["dimensions"]
        connection.execute(
            f"CREATE TABLE {vectors} (chunk_id TEXT PRIMARY KEY, embedding vector({dimensions}) NOT NULL)"
        )
        # In the row, not in a side table: an exact scan reads every vector.
        connection.execute(f"ALTER TABLE {vectors} ALTER COLUMN embedding SET STORAGE PLAIN")
        connection.execute(
            f"CREATE TABLE {documents} (chunk_id TEXT PRIMARY KEY, length BIGINT NOT NULL)"
        )
        connection.execute(
            f"CREATE TABLE {postings} (term TEXT NOT NULL, chunk_id TEXT NOT NULL, "
            "tf BIGINT NOT NULL, PRIMARY KEY (term, chunk_id))"
        )

    @staticmethod
    def _add(connection, generation, ids, vectors):
        table = _tables(generation)[0]
        with connection.raw.cursor() as cursor:
            with cursor.copy(f"COPY {table} (chunk_id, embedding) FROM STDIN") as copy:
                for chunk_id, vector in zip(ids, vectors, strict=True):
                    copy.write_row((chunk_id, vector_text(vector)))

    @staticmethod
    def _add_keyword(connection, generation, chunks):
        _, documents, postings = _tables(generation)
        with connection.raw.cursor() as cursor:
            with cursor.copy(f"COPY {documents} (chunk_id, length) FROM STDIN") as copy:
                counted = [(chunk["id"], Counter(tokens(chunk["text"]))) for chunk in chunks]
                for chunk_id, frequencies in counted:
                    copy.write_row((chunk_id, sum(frequencies.values())))
            with cursor.copy(f"COPY {postings} (term, chunk_id, tf) FROM STDIN") as copy:
                for chunk_id, frequencies in counted:
                    for term, tf in frequencies.items():
                        copy.write_row((term, chunk_id, tf))

    @staticmethod
    def _publish(connection, generation, spec):
        vectors, documents, postings = _tables(generation)
        dimensions = spec["embedding"]["dimensions"]
        vector_seal, count = _vector_seal(connection, vectors, dimensions)
        if count != spec["chunk_count"]:
            raise StorageError("INDEX_CONTENT_INVALID")
        connection.execute(f"ANALYZE {vectors}")
        connection.execute(f"ANALYZE {postings}")
        keyword_seal = _keyword_seal(connection, documents, postings)
        with transaction(connection):
            connection.execute(
                "INSERT INTO index_refs VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (spec_hash) DO UPDATE "
                "SET generation=excluded.generation, spec_json=excluded.spec_json, "
                "vector_seal=excluded.vector_seal, keyword_seal=excluded.keyword_seal, "
                "published_at=excluded.published_at",
                (_hash(spec), generation, _json(spec), vector_seal, keyword_seal, time.time()),
            )
            connection.execute(
                "INSERT INTO index_generations VALUES (?, ?)", (generation, time.time())
            )

    @staticmethod
    def _drop(connection, generation):
        for table in _tables(generation):
            try:
                connection.execute(f"DROP TABLE IF EXISTS {table}")
            except Exception:
                pass

    def _retire(self, connection, preserve_corpus_id=None):
        """Keep the newest generations: a handle opened on the last one can finish its work."""
        # Deletion prebuilds a new corpus while the catalog still points to the old
        # one. Even several failed prebuilds must leave the live corpus readable.
        keep = set()
        if preserve_corpus_id is not None:
            keep = {
                row[0]
                for row in connection.execute(
                    "SELECT generation FROM index_refs WHERE "
                    "CAST(spec_json AS jsonb)->>'corpus_id' = ?",
                    (preserve_corpus_id,),
                )
            }
        rows = connection.execute(
            "SELECT generation FROM index_generations ORDER BY published_at DESC"
        ).fetchall()
        for (generation,) in rows[KEEP_GENERATIONS:]:
            if generation in keep:
                continue
            with transaction(connection):
                connection.execute("DELETE FROM index_refs WHERE generation = ?", (generation,))
                connection.execute(
                    "DELETE FROM index_generations WHERE generation = ?", (generation,)
                )
            self._drop(connection, generation)
