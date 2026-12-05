"""Lazy local embedding adapter; initialize explicitly before retrieval."""

from kb_agent.retrieval.interfaces import RetrievalError
from kb_agent.retrieval.models import load_desktop_embedding, model_fingerprint, query_prompt


class DesktopEmbedding:
    def __init__(self, settings):
        self._settings = settings
        self._model = None
        self.fingerprint = model_fingerprint(settings, query_prompt(settings.embedding_model))

    def _encode(self, texts):
        self._load()
        if any(
            len(self._model.tokenizer.encode(text, add_special_tokens=True, verbose=False))
            > self._model.max_seq_length
            for text in texts
        ):
            raise RetrievalError("QUESTION_TOO_LONG")
        return self._model.encode(
            texts, prompt="", batch_size=8, normalize_embeddings=True, show_progress_bar=False
        ).tolist()

    def _load(self):
        if self._model is None:
            self._model, _ = load_desktop_embedding(self._settings)

    def prepare(self):
        self._load()

    def chunk_records(self, records):
        from kb_agent.retrieval.local_demo import make_chunks

        self._load()
        return make_chunks(
            records,
            self._model.tokenizer,
            self._model.max_seq_length,
            profile=getattr(self._settings, "chunking_profile", "recursive-v1"),
        )

    def encode_documents(self, texts):
        return self._encode(texts)

    def encode_query(self, query):
        return self._encode([self.fingerprint["query_prompt"] + query])[0]


def create_embedding(settings):
    """The embedding backend the settings name (#1): local models, or an API endpoint."""
    if getattr(settings, "embedding_backend", "local") == "api":
        from kb_agent.retrieval.api_embedding import ApiEmbedding

        return ApiEmbedding(settings)
    return DesktopEmbedding(settings)
