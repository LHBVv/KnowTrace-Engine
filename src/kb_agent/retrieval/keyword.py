"""Versioned, local inverted index. Scores are BM25, never cosine distances."""

import hashlib
import json
import math
import re
import sqlite3
import threading
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass

from kb_agent.retrieval.interfaces import RetrievalError, validate_query
from kb_agent.storage.database import StorageError, checked_local_path

KEYWORD_SPEC = {
    "version": 1,
    "tokenizer": "nfkc-casefold:cjk-basic-bigram:single-han:latin-numeric-ids-v1",
    "scope": "chunk-text-with-context",
    "stopwords": "none",
    "k1": 1.2,
    "b": 0.75,
}


def tokens(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    for part in re.findall(r"[a-z0-9]+(?:[-_/.][a-z0-9]+)*|[\u4e00-\u9fff]+", text):
        if "\u4e00" <= part[0] <= "\u9fff" and len(part) > 1:
            yield from (part[i : i + 2] for i in range(len(part) - 1))
        else:
            yield part


@dataclass(frozen=True)
class KeywordHit:
    chunk_id: str
    score: float
    score_type: str = "bm25"

    def __post_init__(self):
        if (
            type(self.chunk_id) is not str
            or not self.chunk_id
            or type(self.score) not in (int, float)
            or not math.isfinite(self.score)
            or self.score < 0
            or self.score_type != "bm25"
        ):
            raise RetrievalError("INDEX_RESULT_INVALID")


def query_terms(query, top_k):
    """The distinct terms of a checked query."""
    validate_query(query, top_k)
    if len(query) > 1000:
        raise RetrievalError("QUESTION_TOO_LONG")
    terms = list(dict.fromkeys(tokens(query)))
    if len(terms) > 256:
        raise RetrievalError("QUESTION_TOO_LONG")
    return terms


def bm25(rows, lengths, average, within=None):
    """(chunk ID, score) by falling score, chunk ID on ties, from (term, chunk ID, tf) rows."""
    dfs = Counter(term for term, _, _ in rows)
    scores = defaultdict(float)
    for term, chunk_id, tf in rows:
        if within is not None and chunk_id not in within:
            continue
        df = dfs[term]
        idf = math.log(1 + (len(lengths) - df + 0.5) / (df + 0.5))
        norm = KEYWORD_SPEC["k1"] * (
            1 - KEYWORD_SPEC["b"] + KEYWORD_SPEC["b"] * lengths[chunk_id] / average
        )
        scores[chunk_id] += idf * tf * (KEYWORD_SPEC["k1"] + 1) / (tf + norm)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def _seal(connection):
    digest = hashlib.sha256()
    for sql in (
        "SELECT chunk_id, length FROM documents ORDER BY chunk_id",
        "SELECT term, chunk_id, tf FROM postings ORDER BY term, chunk_id",
    ):
        for row in connection.execute(sql):
            digest.update(json.dumps(tuple(row), ensure_ascii=False).encode("utf-8") + b"\n")
    return digest.hexdigest()


def build_keyword(path, chunks, binding):
    """Create only a new derived DB; the containing generation is not ready yet."""
    path = checked_local_path(path)
    connection = None
    try:
        with path.open("xb"):
            pass
        connection = sqlite3.connect(path)
        connection.execute("PRAGMA foreign_keys=ON")
        with connection:
            connection.execute(
                "CREATE TABLE documents (chunk_id TEXT PRIMARY KEY, length INTEGER NOT NULL CHECK(length >= 0))"
            )
            connection.execute(
                "CREATE TABLE postings (term TEXT NOT NULL, chunk_id TEXT NOT NULL REFERENCES documents(chunk_id), tf INTEGER NOT NULL CHECK(tf > 0), PRIMARY KEY(term, chunk_id))"
            )
            connection.execute(
                "CREATE TABLE manifest (binding TEXT NOT NULL, spec TEXT NOT NULL, seal TEXT NOT NULL)"
            )
            for chunk in chunks:
                frequencies = Counter(tokens(chunk["text"]))
                connection.execute(
                    "INSERT INTO documents VALUES (?, ?)", (chunk["id"], sum(frequencies.values()))
                )
                connection.executemany(
                    "INSERT INTO postings VALUES (?, ?, ?)",
                    [(term, chunk["id"], tf) for term, tf in frequencies.items()],
                )
            connection.execute(
                "INSERT INTO manifest VALUES (?, ?, ?)",
                (binding, json.dumps(KEYWORD_SPEC, sort_keys=True), _seal(connection)),
            )
    except (OSError, sqlite3.Error, ValueError, TypeError, OverflowError):
        raise StorageError("KEYWORD_BUILD_FAILED") from None
    finally:
        if connection is not None:
            connection.close()


class KeywordIndex:
    def __init__(self, path, *, binding, chunk_ids):
        self._connection = None
        self._lock = threading.Lock()
        try:
            path = checked_local_path(path)
            # API initialization, task execution and shutdown may use different
            # threads. Serialize this read-only connection, including close.
            self._connection = sqlite3.connect(
                path.as_uri() + "?mode=ro", uri=True, check_same_thread=False
            )
            connection = self._connection
            manifest = connection.execute("SELECT binding, spec, seal FROM manifest").fetchall()
            if len(manifest) != 1 or manifest[0][:2] != (
                binding,
                json.dumps(KEYWORD_SPEC, sort_keys=True),
            ):
                raise ValueError
            lengths = dict(connection.execute("SELECT chunk_id, length FROM documents"))
            if set(lengths) != set(chunk_ids) or any(
                type(n) is not int or n < 0 for n in lengths.values()
            ):
                raise ValueError
            if (
                connection.execute("PRAGMA quick_check").fetchone() != ("ok",)
                or connection.execute("PRAGMA foreign_key_check").fetchone()
            ):
                raise ValueError
            if _seal(connection) != manifest[0][2]:
                raise ValueError
            self._lengths = lengths
            self._average = sum(lengths.values()) / max(1, len(lengths))
        except BaseException as exc:
            self.close()
            if isinstance(exc, Exception):
                raise StorageError("KEYWORD_INDEX_INVALID") from None
            raise

    def search(self, query, top_k=5, *, within=None):
        """BM25 over the whole index; ``within`` limits the hits to those chunk IDs (#88).

        Term statistics stay those of the whole index, so a filter changes which chunks can
        rank, not how a chunk scores.
        """
        with self._lock:
            return self._search(query, top_k, within)

    def _search(self, query, top_k, within=None):
        if self._connection is None:
            raise RetrievalError("RETRIEVAL_CLOSED")
        terms = query_terms(query, top_k)
        if not terms or not self._average:
            return ()
        try:
            placeholders = ",".join("?" for _ in terms)
            rows = self._connection.execute(
                f"SELECT term, chunk_id, tf FROM postings WHERE term IN ({placeholders})", terms
            ).fetchall()
            scored = bm25(rows, self._lengths, self._average, within)
            return tuple(KeywordHit(chunk_id, score) for chunk_id, score in scored[:top_k])
        except (sqlite3.Error, KeyError, ValueError, TypeError, OverflowError):
            raise RetrievalError("RETRIEVAL_FAILED") from None

    def close(self):
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None
