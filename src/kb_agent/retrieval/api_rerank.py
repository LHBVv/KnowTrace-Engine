"""#98: reranking scores from a hosted rerank endpoint, as an option.

Off by default (``reranker_backend = "local"``). With ``"api"`` each candidate list (at most
20 texts, as for the local reranker) goes to ``POST {reranker_api_base_url}/rerank`` as
``{model, query, documents, top_n, return_documents: false}``, the request shape hosted
rerank services share; the reply's ``results`` give one ``relevance_score`` per input
``index``, and every index must come back exactly once with a finite score. The scores
replace the local model's in the same ranking (stable ties keep retrieval order).

The final plan wants the hosted service to run the model the evaluation measured (Qwen3-
Reranker-0.6B), checked by a retrieval-only comparison before it becomes a deployment
default; nothing here chooses or calls a vendor. Transport, key and failure rules are the
embedding client's (``api_embedding.post_json``): key only from ``reranker_api_key_env``,
plain http only on loopback, 429/5xx retried twice, provider error bodies never read,
every failure ``RETRIEVAL_FAILED``. A question too long for the hosted model is the
provider's refusal (RETRIEVAL_FAILED), not ``QUESTION_TOO_LONG``: there is no local
tokenizer to count with.
"""

import json
import math

from kb_agent.retrieval.api_embedding import MAX_REPLY_BYTES, _failed, _reject, post_json

MAX_TEXTS = 20


def scores_from(raw, count):
    """The reply's relevance scores in input order, or RETRIEVAL_FAILED."""
    try:
        if len(raw) > MAX_REPLY_BYTES:
            raise ValueError
        results = json.loads(raw.decode("utf-8"), parse_constant=_reject)["results"]
        if type(results) is not list or len(results) != count:
            raise ValueError
        scores = [None] * count
        for item in results:
            index, score = item["index"], item["relevance_score"]
            if (
                type(index) is not int
                or not 0 <= index < count
                or scores[index] is not None
                or type(score) not in (int, float)
                or not math.isfinite(score)
            ):
                raise ValueError
            scores[index] = float(score)
        return scores
    except (KeyError, TypeError, ValueError, UnicodeError, RecursionError, OverflowError):
        raise _failed() from None


class ApiReranker:
    def __init__(self, settings, *, post=post_json):
        self._settings, self._post = settings, post

    def score(self, question, texts):
        from kb_agent.retrieval.models import ranked_indices

        if not texts:
            return []
        if len(texts) > MAX_TEXTS:
            raise ValueError("RERANK_INVALID")
        settings = self._settings
        raw = self._post(
            settings.reranker_api_base_url,
            settings.reranker_api_key_env,
            settings.reranker_api_timeout_seconds,
            "/rerank",
            dict(
                model=settings.reranker_api_model,
                query=question,
                documents=list(texts),
                top_n=len(texts),
                return_documents=False,
            ),
        )
        scores = scores_from(raw, len(texts))
        ranked_indices(scores, len(texts))
        return scores

    def close(self):
        pass


def create_reranker(settings):
    """The reranker the settings name (#98): the local Qwen3 model, or an API endpoint."""
    if getattr(settings, "reranker_backend", "local") == "api":
        return ApiReranker(settings)
    from kb_agent.retrieval.models import QwenReranker

    return QwenReranker(settings)
