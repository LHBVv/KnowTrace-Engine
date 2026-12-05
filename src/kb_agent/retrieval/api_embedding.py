"""#1: document and query vectors from an OpenAI-compatible embeddings endpoint.

Off by default (``embedding_backend = "local"``). With ``"api"`` the vectors come from a
hosted model, e.g. the same BGE-M3 the local backend runs. Chunking keeps the tokenizer of
the local model files (``embedding_model_dir``, loaded by transformers exactly as the local
backend loads it, without the weights): the ``tokenizers`` package reading
``tokenizer.json`` directly counts trailing whitespace differently, which would move chunk
boundaries. So the chunks are the local backend's chunks and only the vectors' origin
differs. The fingerprint names the endpoint's model with "api" as its device and dtype: a
library built one way is rebuilt to switch, never mixed.

Batches of ``embedding_api_batch`` texts go out at most ``embedding_api_concurrency`` at a
time, in order; a 429 or 5xx is retried twice with a growing pause, anything else fails.
The key comes only from the environment variable ``embedding_api_key_env``; provider error
bodies are never read (they may echo the request) and no URL or text reaches an error.
Every vector must have the configured dimensions (``embedding_api_dimensions``, the
model's own size; no ``dimensions`` field is sent) and finite values; it is normalized
here, so a provider that does not normalize gives the same cosine ranking. Questions carry
the fingerprint's query prompt (``embedding_api_query_prompt``), documents none.
"""

import importlib
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from typing import Any

from kb_agent.llm.gateway import GatewayError
from kb_agent.llm.openai_compatible import _endpoint
from kb_agent.retrieval.checkpoints import checkpoint
from kb_agent.retrieval.interfaces import RetrievalError

DIMENSIONS = 1024  # BGE-M3's; embedding_api_dimensions for another model
MAX_TOKENS = 8192
RETRIES = 2
MAX_REPLY_BYTES = 64 * 1024 * 1024
RETRYABLE = {429, 500, 502, 503, 504}


def _failed():
    return RetrievalError("RETRIEVAL_FAILED")


def checked_endpoint(base_url):
    """(scheme, host, port, path prefix) of an OpenAI-compatible endpoint, or RETRIEVAL_FAILED.

    The model layer's own address check: plain http only on loopback, no credentials,
    query or fragment in the URL.
    """
    try:
        return _endpoint(base_url)
    except GatewayError:
        raise _failed() from None


def key_from(name):
    """The bearer key from that environment variable, or RETRIEVAL_FAILED; never logged."""
    key = os.environ.get(name)
    if (
        type(key) is not str
        or not 1 <= len(key) <= 4096
        or any(ord(c) <= 32 or ord(c) >= 127 for c in key)
    ):
        raise _failed()
    return key


def endpoint(settings):
    return checked_endpoint(settings.embedding_api_base_url)


def api_key(settings):
    return key_from(settings.embedding_api_key_env)


def _pause(seconds):
    """A retry pause that still honours the request's own stop and deadline."""
    end = time.monotonic() + seconds
    while (left := end - time.monotonic()) > 0:
        checkpoint()
        time.sleep(min(0.05, left))


def post_json(base_url, key_env, timeout, path, payload):
    """POST one JSON request; the raw reply body. Retries only 429 and 5xx.

    The calling request's checkpoint (its cancellation or deadline, when one is installed)
    runs before every attempt and through every retry pause; an attempt in flight still
    runs up to ``timeout`` seconds. Provider error bodies are never read.
    """
    scheme, host, port, prefix = checked_endpoint(base_url)
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key_from(key_env)}
    cls = HTTPSConnection if scheme == "https" else HTTPConnection
    for attempt in range(RETRIES + 1):
        checkpoint()
        connection = cls(host, port, timeout=timeout)
        try:
            connection.request("POST", prefix + path, body=body, headers=headers)
            response = connection.getresponse()
            if response.status in RETRYABLE and attempt < RETRIES:
                _pause(0.5 * 2**attempt)
                continue
            if response.status != 200:
                raise _failed()
            raw = response.read(MAX_REPLY_BYTES + 1)
        except (OSError, HTTPException):
            if attempt < RETRIES:
                _pause(0.5 * 2**attempt)
                continue
            raise _failed() from None
        finally:
            connection.close()
        return raw
    raise _failed()


def post_embeddings(settings, texts):
    """One embeddings request; the vectors in input order."""
    raw = post_json(
        settings.embedding_api_base_url,
        settings.embedding_api_key_env,
        settings.embedding_api_timeout_seconds,
        "/embeddings",
        dict(model=settings.embedding_api_model, input=list(texts), encoding_format="float"),
    )
    return vectors(raw, len(texts), getattr(settings, "embedding_api_dimensions", DIMENSIONS))


def vectors(raw, count, dimensions=DIMENSIONS):
    """Validate an embeddings reply and return its unit vectors in input order."""
    try:
        if len(raw) > MAX_REPLY_BYTES:
            raise ValueError
        reply = json.loads(raw.decode("utf-8"), parse_constant=_reject)
        data = reply["data"]
        if type(data) is not list or len(data) != count:
            raise ValueError
        ordered = sorted(data, key=lambda item: item["index"])
        if [item["index"] for item in ordered] != list(range(count)):
            raise ValueError
        result = []
        for item in ordered:
            vector = item["embedding"]
            if (
                type(vector) is not list
                or len(vector) != dimensions
                or any(type(x) not in (int, float) or not math.isfinite(x) for x in vector)
            ):
                raise ValueError
            norm = math.sqrt(sum(x * x for x in vector))
            if norm == 0:
                raise ValueError
            result.append([x / norm for x in vector])
        return result
    except (KeyError, TypeError, ValueError, UnicodeError, RecursionError, OverflowError):
        raise _failed() from None


def _reject(value):
    raise ValueError(value)


class ApiEmbedding:
    def __init__(self, settings, *, post=post_embeddings):
        from kb_agent.retrieval.models import model_fingerprint, query_prompt

        self._settings, self._post = settings, post
        self._tokenizer: Any = None  # transformers' tokenizer, loaded on first use
        self.fingerprint = model_fingerprint(settings, query_prompt(settings.embedding_model))

    def _load(self):
        if self._tokenizer is None:
            from kb_agent.asset_verification import verify_embedding_tokenizer

            verify_embedding_tokenizer(self._settings)
            transformers = importlib.import_module("transformers")
            self._tokenizer = transformers.AutoTokenizer.from_pretrained(
                str(self._settings.embedding_model_dir), local_files_only=True
            )

    def prepare(self):
        self._load()
        endpoint(self._settings)
        api_key(self._settings)

    def chunk_records(self, records):
        from kb_agent.retrieval.local_demo import make_chunks

        self._load()
        return make_chunks(
            records,
            self._tokenizer,
            MAX_TOKENS,
            profile=getattr(self._settings, "chunking_profile", "recursive-v1"),
        )

    def _encode(self, texts):
        self._load()
        if any(
            len(self._tokenizer.encode(text, add_special_tokens=True, verbose=False)) > MAX_TOKENS
            for text in texts
        ):
            raise RetrievalError("QUESTION_TOO_LONG")
        size = self._settings.embedding_api_batch
        batches = [texts[i : i + size] for i in range(0, len(texts), size)]
        if len(batches) <= 1:
            return [v for batch in batches for v in self._post(self._settings, batch)]
        with ThreadPoolExecutor(self._settings.embedding_api_concurrency) as pool:
            done = list(pool.map(lambda batch: self._post(self._settings, batch), batches))
        return [vector for batch in done for vector in batch]

    def encode_documents(self, texts):
        return self._encode(list(texts))

    def encode_query(self, query):
        return self._encode([self.fingerprint["query_prompt"] + query])[0]
