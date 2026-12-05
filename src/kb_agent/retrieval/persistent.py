"""Immutable Chroma/keyword generations, published together by an atomic ref.

Derived generation data is retained on failure; only a validated ref is usable.
"""

import hashlib
import json
import math
import os
import re
import sqlite3
import struct
from uuid import uuid4

from kb_agent.retrieval.devices import DEVICES
from kb_agent.retrieval.interfaces import RetrievalError, SearchHit, validate_query
from kb_agent.retrieval.keyword import KEYWORD_SPEC, KeywordIndex, build_keyword
from kb_agent.storage.corpus import SnapshotRepository
from kb_agent.storage.database import StorageError, checked_local_path

COLLECTION = "kb-chunks"
# Chunks per index-build step, by embedding device (#75). A hosted model (#1) gets steps
# big enough for its batches to go out concurrently (embedding_api_batch 32 x concurrency
# 8): at 8 a step was one 8-text request at a time, 1-3 chunks a second on SiliconFlow.
BUILD_STEP = {"cpu": 8, "cuda": 64, "api": 256}
MAX_REF_BYTES = 32 * 1024


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _hash(value):
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _vector_key(fingerprint, text):
    return _hash(
        {"embedding": fingerprint, "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
    )


FINGERPRINT_FIELDS = frozenset(
    {
        "model",
        "revision",
        "dimensions",
        "query_prompt",
        "normalize",
        "chunking",
        "max_tokens",
        "dtype",
        "device",
    }
)


def _spec(repository, fingerprint):
    try:
        if not isinstance(repository, SnapshotRepository):
            raise ValueError
        fields = {k: v for k, v in fingerprint.items() if k != "sha256"}
        # A hosted embedding (#1) names its device and dtype "api" and the local tokenizer
        # that decides its chunks; every other field is checked as for a local model.
        hosted = fields.get("device") == "api"
        if (
            set(fields) != FINGERPRINT_FIELDS | ({"tokenizer"} if hosted else set())
            or fingerprint.get("sha256") != _hash(fields)
            or any(
                type(fields[k]) is not str or not fields[k]
                for k in ("model", "revision", "chunking")
            )
            or type(fields["query_prompt"]) is not str
            or type(fields["dimensions"]) is not int
            or not 1 <= fields["dimensions"] <= 65536
            or type(fields["max_tokens"]) is not int
            or fields["max_tokens"] < 1
            or fields["normalize"] is not True
            or fields["dtype"] != ("api" if hosted else "float32")
            or not hosted
            and fields["device"] not in DEVICES
            or hosted
            and (type(fields["tokenizer"]) is not str or not fields["tokenizer"])
        ):
            raise ValueError
        chunks = repository.chunks()
        if any(
            row.get("embedding_version") != fingerprint["sha256"]
            or row.get("chunker_version") != fields["chunking"]
            for row in repository.records()
        ):
            raise StorageError("INDEX_FINGERPRINT_MISMATCH")
        spec = dict(
            version=1,
            corpus_id=repository.corpus_id,
            embedding=json.loads(_json(fingerprint)),
            keyword=KEYWORD_SPEC.copy(),
            chunk_count=len(chunks),
            chunk_digest=_hash(chunks),
        )
        if (
            len(
                _json({"generation": "0" * 32, "spec": spec, "vector_seal": "0" * 64}).encode(
                    "utf-8"
                )
            )
            > MAX_REF_BYTES
        ):
            raise ValueError
        return spec, chunks
    except StorageError:
        raise
    except (AttributeError, TypeError, ValueError, UnicodeError, RecursionError):
        raise StorageError("INDEX_SPEC_INVALID") from None


def _vectors(vectors, count, dimensions):
    if not isinstance(vectors, (list, tuple)) or len(vectors) != count:
        raise StorageError("INDEX_VECTOR_INVALID")
    for vector in vectors:
        if (
            not isinstance(vector, (list, tuple))
            or len(vector) != dimensions
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in vector)
            or not math.isclose(sum(v * v for v in vector), 1.0, rel_tol=1e-3, abs_tol=1e-3)
        ):
            raise StorageError("INDEX_VECTOR_INVALID")
    return vectors


class VectorCache:
    """Derived vectors only, keyed by exact text and the full embedding fingerprint.

    A cache hit never supplies a document or grants access to one. Callers obtain
    text exclusively from the currently authorized snapshot. Each batch commits
    independently so a stopped import can reuse completed model work.
    """

    def __init__(self, root, fingerprint):
        path = checked_local_path(root / "vector-cache.sqlite3")
        for suffix in ("-journal", "-wal", "-shm"):
            checked_local_path(path.with_name(path.name + suffix))
        self.fingerprint, self.dimensions = fingerprint, fingerprint["dimensions"]
        self.connection = sqlite3.connect(path, timeout=5)
        try:
            self.connection.execute(
                "CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, vector BLOB NOT NULL, seal TEXT NOT NULL)"
            )
            self.connection.commit()
        except BaseException:
            self.connection.close()
            raise

    def key(self, text):
        return _vector_key(self.fingerprint, text)

    @staticmethod
    def seal(key, blob):
        return hashlib.sha256(key.encode("ascii") + b"\0" + blob).hexdigest()

    def get(self, key):
        row = self.connection.execute(
            "SELECT CASE WHEN length(vector)=? THEN vector END, seal FROM vectors WHERE key=?",
            (4 * self.dimensions, key),
        ).fetchone()
        if row is None:
            return None
        try:
            blob, seal = row
            if (
                type(blob) is not bytes
                or len(blob) != 4 * self.dimensions
                or self.seal(key, blob) != seal
            ):
                return None
            vector = list(struct.unpack(f"<{self.dimensions}f", blob))
            return _vectors([vector], 1, self.dimensions)[0]
        except (StorageError, ValueError, TypeError, struct.error):
            return None

    def put(self, values):
        with self.connection:
            for key, vector in values.items():
                blob = struct.pack(f"<{self.dimensions}f", *vector)
                self.connection.execute(
                    "INSERT OR REPLACE INTO vectors VALUES (?, ?, ?)",
                    (key, blob, self.seal(key, blob)),
                )

    def retain(self, keys):
        """Drop every row outside keys, including other fingerprints and removed text."""
        with self.connection:
            self.connection.execute("CREATE TEMP TABLE IF NOT EXISTS keep (key TEXT PRIMARY KEY)")
            self.connection.execute("DELETE FROM keep")
            self.connection.executemany(
                "INSERT OR IGNORE INTO keep VALUES (?)", ((k,) for k in keys)
            )
            self.connection.execute("DELETE FROM vectors WHERE key NOT IN (SELECT key FROM keep)")
            self.connection.execute("DELETE FROM keep")

    def close(self):
        self.connection.close()


def retain_vectors(root, fingerprint, texts):
    """Keep only cached vectors that the remaining snapshot still needs."""
    cache = VectorCache(root, fingerprint)
    try:
        cache.retain({cache.key(text) for text in texts})
    finally:
        cache.close()


def embed_chunks(spec, chunks, embedder, root, reuse, add, progress):
    """Every chunk's vector, reused from the cache or encoded, handed to ``add`` step by step.

    Returns (completed, reused). Each step encodes once, commits once to the vector cache and
    adds once to the index. On the GPU steps of 8 left most of a build outside the model (#75:
    64 per step took a 3,000-chunk probe from 78 to 126 chunks/s); on the CPU the model
    dominates, short steps keep stops prompt, and CPU builds encode as before.
    """
    total, completed, reused = len(chunks), 0, 0
    cache = None
    try:
        cache = VectorCache(root, spec["embedding"])
    except (sqlite3.Error, OSError):
        pass  # Derived cache is optional; retain a damaged file for diagnosis.
    try:
        progress("embedding", 0, total, 0)
        step = BUILD_STEP.get(spec["embedding"].get("device"), 8)
        for start in range(0, total, step):
            if embedder.fingerprint != spec["embedding"]:
                raise StorageError("INDEX_FINGERPRINT_MISMATCH")
            batch = chunks[start : start + step]
            keys = [_vector_key(spec["embedding"], c["text"]) for c in batch]
            try:
                values = {
                    key: cache.get(key) if reuse and cache is not None else None for key in keys
                }
            except sqlite3.Error:
                _cleanup(cache)
                cache = None
                values = dict.fromkeys(keys)
            missing = {
                key: chunk["text"]
                for key, chunk in zip(keys, batch, strict=True)
                if values[key] is None
            }
            if missing:
                try:
                    encoded = embedder.encode_documents(list(missing.values()))
                except MemoryError:
                    raise StorageError("INDEX_MEMORY_LIMIT") from None
                except Exception as exc:
                    code = (
                        "INDEX_CHUNK_TOO_LONG"
                        if isinstance(exc, RetrievalError) and exc.code == "QUESTION_TOO_LONG"
                        else "INDEX_EMBEDDING_FAILED"
                    )
                    raise StorageError(code) from None
                if embedder.fingerprint != spec["embedding"]:
                    raise StorageError("INDEX_FINGERPRINT_MISMATCH")
                encoded = _vectors(encoded, len(missing), spec["embedding"]["dimensions"])
                fresh = dict(zip(missing, encoded, strict=True))
                if cache is not None:
                    try:
                        cache.put(fresh)
                    except sqlite3.Error:
                        _cleanup(cache)
                        cache = None
                values.update(fresh)
            add([c["id"] for c in batch], [values[key] for key in keys])
            completed += len(batch)
            reused += len(batch) - len(missing)
            progress("embedding", completed, total, reused)
        return completed, reused
    finally:
        _cleanup(cache)


def local_chroma_client(path):
    """Create a local client without changing shared environment or cwd."""
    from kb_agent.retrieval.local_demo import local_chroma_module

    chromadb = local_chroma_module()
    from chromadb.config import Settings

    settings = Settings(
        _env_file=None,
        anonymized_telemetry=False,
        allow_reset=False,
        chroma_api_impl="chromadb.api.rust.RustBindingsAPI",
    )
    return chromadb.PersistentClient(path=str(path), settings=settings)


def _validate_collection(collection, ids, dimensions, *, keep=False):
    """The vector seal; with ``keep``, also (ids, float32 unit-row matrix) in seal order (#78)."""
    # The SDK's configuration property can construct a stored embedding function. KnowTrace
    # supplies its own vectors; Chroma 1.5.9 serializes a missing function as {"type": "legacy"}.
    config = collection.configuration_json
    if (
        not isinstance(config, dict)
        or not isinstance(config.get("hnsw"), dict)
        or config["hnsw"].get("space") != "cosine"
        or config.get("spann") is not None
        or config.get("embedding_function") not in (None, {"type": "legacy"})
    ):
        raise StorageError("INDEX_CONTENT_INVALID")
    if collection.count() != len(ids):
        raise StorageError("INDEX_CONTENT_INVALID")
    digest = hashlib.sha256()
    ordered = sorted(ids)
    kept = []
    for offset in range(0, len(ids), 512):
        batch = ordered[offset : offset + 512]
        result = collection.get(ids=batch, include=["embeddings"])
        found = result["ids"]
        if len(found) != len(batch) or set(found) != set(batch):
            raise StorageError("INDEX_CONTENT_INVALID")
        raw = vectors = result["embeddings"]
        # Chroma returns numpy arrays; the injected test backend returns lists.
        if hasattr(vectors, "tolist"):
            vectors = vectors.tolist()
        _vectors(vectors, len(batch), dimensions)
        by_id = dict(zip(found, vectors, strict=True))
        for chunk_id in batch:
            digest.update(chunk_id.encode("utf-8") + b"\0")
            digest.update(struct.pack(f"<{dimensions}f", *by_id[chunk_id]))
        if keep:
            import numpy

            position = {chunk_id: i for i, chunk_id in enumerate(found)}
            kept.append(numpy.asarray(raw, dtype=numpy.float32)[[position[c] for c in batch]])
    if not keep:
        return digest.hexdigest()
    import numpy

    matrix = numpy.vstack(kept) if kept else numpy.zeros((0, dimensions), dtype=numpy.float32)
    # The seal accepts unit length within 1e-3; renormalize once, as Chroma's cosine space does.
    matrix /= numpy.linalg.norm(matrix, axis=1, keepdims=True)
    return digest.hexdigest(), (tuple(ordered), matrix)


def _exact_nearest(exact, vector, count, rows=None):
    """Cosine distance to every stored vector; ties keep the sorted chunk-ID order (#78).

    ``rows`` (ascending positions in the sorted IDs) limits the result to those vectors (#88).
    """
    import numpy

    ids, matrix = exact
    # With unit rows and a unit query, the cosine distance is 1 - dot product.
    query = numpy.asarray(vector, dtype=numpy.float32)
    distance = 1.0 - matrix @ (query / numpy.linalg.norm(query))
    if rows is not None:
        order = rows[numpy.argsort(distance[rows], kind="stable")[:count]]
    else:
        order = numpy.argsort(distance, kind="stable")[:count]
    return [ids[i] for i in order], [float(distance[i]) for i in order]


def _cleanup(*resources):
    """Attempt every release while preserving the error already being handled."""
    for resource in resources:
        if resource is not None:
            try:
                resource.close()
            except BaseException:
                pass


class PersistentIndex:
    # Both searches take ``within``, a set of chunk IDs the result is limited to (#88).
    supports_within = True

    def __init__(self, client, collection, keyword, embedder, spec, *, reused, exact=None):
        self._client, self._collection, self._keyword = client, collection, keyword
        self._embedder, self._spec = embedder, spec
        self._closed = False
        self.reused = reused
        self._ids = set(keyword._lengths)
        # (ids, matrix) for exact search (#78); None keeps the collection's HNSW search.
        self._exact = exact
        self._rows = None

    @property
    def corpus_id(self):
        return self._spec["corpus_id"]

    def _exact_rows(self, within):
        import numpy

        if self._rows is None:
            self._rows = {chunk_id: i for i, chunk_id in enumerate(self._exact[0])}
        return numpy.array(sorted(self._rows[c] for c in within), dtype=numpy.int64)

    def stored_vectors(self, chunk_ids):
        result = self._collection.get(ids=chunk_ids, include=["embeddings"])
        vectors = result["embeddings"]
        if hasattr(vectors, "tolist"):
            vectors = vectors.tolist()
        by_id = dict(zip(result["ids"], vectors, strict=True))
        return [by_id[chunk_id] for chunk_id in chunk_ids]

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
            if self._exact is not None:
                rows = None if within is None else self._exact_rows(within)
                ids, distances = _exact_nearest(self._exact, vector, count, rows)
            else:
                # Chroma searches only the given IDs when they are passed (1.x).
                result = self._collection.query(
                    query_embeddings=[vector],
                    n_results=count,
                    include=["distances"],
                    **({} if within is None else {"ids": sorted(within)}),
                )
                ids, distances = result["ids"][0], result["distances"][0]
            if (
                len(ids) != len(distances)
                or len(ids) != count
                or len(set(ids)) != len(ids)
                or not set(ids) <= allowed
            ):
                raise ValueError
            hits = []
            for chunk_id, distance in zip(ids, distances, strict=True):
                if (
                    type(distance) not in (int, float)
                    or not math.isfinite(distance)
                    or not -1e-5 <= distance <= 2.00001
                ):
                    raise ValueError
                hits.append(SearchHit(chunk_id, min(2.0, max(0.0, distance))))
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
        return self._keyword.search(query, top_k, within=within)

    def close(self):
        self._closed = True
        failure = None
        for name in ("_keyword", "_client"):
            resource = getattr(self, name)
            if resource is None:
                continue
            try:
                resource.close()  # Never delete the collection.
            except BaseException as exc:
                if failure is None or not isinstance(exc, Exception):
                    failure = exc
            else:
                setattr(self, name, None)
        if failure is not None:
            if not isinstance(failure, Exception):
                raise failure
            raise RetrievalError("RETRIEVAL_FAILED") from None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if exc[0] is None:
            self.close()
        else:
            _cleanup(self)


class IndexStore:
    def __init__(self, data_dir, *, client_factory=local_chroma_client, exact=False):
        self.root = checked_local_path(checked_local_path(data_dir) / "storage" / "indexes")
        self._client_factory = client_factory
        self._exact = exact
        self.progress = lambda phase, completed, total, reused: None

    def _reference(self, spec):
        return checked_local_path(self.root / "refs" / (_hash(spec) + ".json"))

    def _load(self, spec):
        path = self._reference(spec)
        try:
            with path.open("rb") as stream:
                raw = stream.read(MAX_REF_BYTES + 1)
            if len(raw) > MAX_REF_BYTES:
                raise ValueError
            ref = json.loads(raw)
            if (
                set(ref) != {"generation", "spec", "vector_seal"}
                or ref["spec"] != spec
                or not re.fullmatch(r"[0-9a-f]{32}", ref["generation"])
                or not re.fullmatch(r"[0-9a-f]{64}", ref["vector_seal"])
            ):
                raise ValueError
            return checked_local_path(self.root / "generations" / ref["generation"]), ref[
                "vector_seal"
            ]
        except FileNotFoundError:
            raise StorageError("INDEX_NOT_BUILT") from None
        except (OSError, ValueError, TypeError, RecursionError):
            raise StorageError("INDEX_MANIFEST_INVALID") from None

    def _open_generation(self, generation, spec, chunks, embedder, vector_seal, *, reused):
        client = keyword = None
        try:
            path = checked_local_path(generation / "chroma")
            if not checked_local_path(path / "chroma.sqlite3").is_file():
                raise StorageError("INDEX_CONTENT_INVALID")
            keyword = KeywordIndex(
                generation / "keyword.sqlite3",
                binding=_hash(spec),
                chunk_ids=[c["id"] for c in chunks],
            )
            client = self._client_factory(path)
            collection = client.get_collection(COLLECTION, embedding_function=None)
            if collection.metadata != {"binding": _hash(spec)}:
                raise StorageError("INDEX_CONTENT_INVALID")
            checked = _validate_collection(
                collection,
                [c["id"] for c in chunks],
                spec["embedding"]["dimensions"],
                keep=self._exact,
            )
            seal, exact = checked if self._exact else (checked, None)
            if seal != vector_seal:
                raise StorageError("INDEX_CONTENT_INVALID")
            return PersistentIndex(
                client, collection, keyword, embedder, spec, reused=reused, exact=exact
            )
        except BaseException as exc:
            _cleanup(keyword, client)
            if isinstance(exc, StorageError) or not isinstance(exc, Exception):
                raise
            raise StorageError("INDEX_OPEN_FAILED") from None

    def open(self, repository, embedder):
        spec, chunks = _spec(repository, embedder.fingerprint)
        generation, vector_seal = self._load(spec)
        return self._open_generation(generation, spec, chunks, embedder, vector_seal, reused=True)

    def build(self, repository, embedder, *, rebuild=False, reuse=None, preserve_corpus_id=None):
        # A repair recomputes every vector; removal, relocation and migrate reuse sealed rows.
        # This backend already keeps each published generation until explicit maintenance.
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
                try:
                    self.progress("ready", total, total, total)
                except BaseException:
                    _cleanup(index)
                    raise
                return index
        generation = checked_local_path(self.root / "generations" / uuid4().hex)
        client = index = None
        try:
            generation.mkdir(parents=True, exist_ok=False)
            client = self._client_factory(checked_local_path(generation / "chroma"))
            collection = client.create_collection(
                COLLECTION,
                embedding_function=None,
                metadata={"binding": _hash(spec)},
                configuration={"hnsw": {"space": "cosine"}},
            )
            completed, reused = embed_chunks(
                spec,
                chunks,
                embedder,
                self.root,
                reuse,
                lambda ids, vectors: collection.add(ids=ids, embeddings=vectors),
                self.progress,
            )
            self.progress("validating", completed, total, reused)
            vector_seal = _validate_collection(
                collection, [c["id"] for c in chunks], spec["embedding"]["dimensions"]
            )
            self.progress("keyword", completed, total, reused)
            build_keyword(generation / "keyword.sqlite3", chunks, _hash(spec))
            if embedder.fingerprint != spec["embedding"]:
                raise StorageError("INDEX_FINGERPRINT_MISMATCH")
            client.close()
            client = None
            self.progress("validating", completed, total, reused)
            index = self._open_generation(
                generation, spec, chunks, embedder, vector_seal, reused=False
            )
            self.progress("publishing", completed, total, reused)
            reference = self._reference(spec)
            reference.parent.mkdir(parents=True, exist_ok=True)
            temporary = reference.with_name(uuid4().hex + ".tmp")
            with temporary.open("xb") as stream:
                stream.write(
                    _json(
                        {"generation": generation.name, "spec": spec, "vector_seal": vector_seal}
                    ).encode("utf-8")
                )
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, reference)
            self.progress("ready", completed, total, reused)
            return index
        except BaseException as exc:
            _cleanup(index, client)
            if isinstance(exc, StorageError) or not isinstance(exc, Exception):
                raise
            raise StorageError("INDEX_BUILD_FAILED") from None
