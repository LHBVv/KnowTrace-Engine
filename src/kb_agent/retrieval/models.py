"""Local adapters for the two embeddings and fixed Qwen reranker (CPU, or CUDA when set, #75)."""

import hashlib
import json
import math

from kb_agent.retrieval.checkpoints import checkpoint
from kb_agent.retrieval.devices import checked_device
from kb_agent.retrieval.local_demo import (
    LocalIndex,
    QueryTooLongError,
    configure_offline,
)
from kb_agent.retrieval.parent_child import LEGACY_PROFILE, chunking
from kb_agent.retrieval_assets import RETRIEVAL_ASSETS

QWEN_QUERY_PROMPT = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
)
# Pairs per reranker forward pass; a cancellation checkpoint runs between passes.
RERANK_BATCH = 2


def query_prompt(model):
    return QWEN_QUERY_PROMPT if model == "qwen3-embedding-0.6b" else ""


def model_fingerprint(settings, query_prompt):
    spec = RETRIEVAL_ASSETS[settings.embedding_model]
    fields = dict(
        model=spec["repo"],
        revision=spec["revision"],
        dimensions=1024,
        query_prompt=query_prompt,
        normalize=True,
        chunking=chunking(getattr(settings, "chunking_profile", LEGACY_PROFILE)),
        max_tokens=8192,
        dtype="float32",
        device=getattr(settings, "embedding_device", "cpu"),
    )
    if getattr(settings, "embedding_backend", "local") == "api":
        # #1: the endpoint's model; its precision is unknown, so dtype and device are
        # "api". The local tokenizer's model stays named: it decides the chunks.
        from urllib.parse import urlsplit

        fields.update(
            model=settings.embedding_api_model,
            dimensions=getattr(settings, "embedding_api_dimensions", 1024),
            query_prompt=(
                QWEN_QUERY_PROMPT
                if getattr(settings, "embedding_api_query_prompt", "none") == "qwen3"
                else query_prompt
            ),
            # The provider too: the same model name served elsewhere may give other vectors.
            revision="api:" + (urlsplit(settings.embedding_api_base_url).hostname or ""),
            dtype="api",
            device="api",
            tokenizer=f"{spec['repo']}@{spec['revision']}",
        )
    fields["sha256"] = hashlib.sha256(
        json.dumps(fields, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    return fields


def load_desktop_embedding(settings):
    # API/CLI entry points require the same verified retrieval assets.
    from kb_agent.asset_verification import verify_embedding

    verify_embedding(settings)
    configure_offline(settings.data_dir / ".cache" / "huggingface")
    import torch
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        str(settings.embedding_model_dir),
        device=checked_device(getattr(settings, "embedding_device", "cpu")),
        local_files_only=True,
        trust_remote_code=False,
        token=False,
        model_kwargs={
            "dtype": torch.float32,
            "weights_only": True,
            "use_safetensors": settings.embedding_model != "bge-m3",
            "attn_implementation": "sdpa",
        },
    )
    model.max_seq_length = 8192
    if model.get_embedding_dimension() != 1024:
        raise ValueError("EMBEDDING_INVALID")
    prompt = model.prompts["query"] if settings.embedding_model == "qwen3-embedding-0.6b" else ""
    if prompt != query_prompt(settings.embedding_model):
        raise ValueError("EMBEDDING_INVALID")
    return model, prompt


class DesktopIndex(LocalIndex):
    """A fresh collection per model; never reuse another model's vectors."""

    def __init__(self, records, *, settings):
        model, prompt = load_desktop_embedding(settings)
        self.fingerprint = model_fingerprint(settings, prompt)
        super().__init__(records, settings=settings, model=model, query_prefix=prompt)


def ranked_indices(scores, count):
    if len(scores) != count or any(
        isinstance(s, bool) or not isinstance(s, (float, int)) or not math.isfinite(s)
        for s in scores
    ):
        raise ValueError("RERANK_INVALID")
    # Stable ties keep the original retrieval order; scores aren't confidence.
    return sorted(range(count), key=lambda i: -scores[i])


class QwenReranker:
    def __init__(self, settings):
        from kb_agent.asset_verification import verify_reranker

        verify_reranker(settings)
        configure_offline(settings.data_dir / ".cache" / "huggingface")
        import torch
        from sentence_transformers import CrossEncoder

        self.device = checked_device(getattr(settings, "reranker_device", "cpu"))
        self.model = CrossEncoder(
            str(settings.reranker_model_dir),
            device=self.device,
            local_files_only=True,
            trust_remote_code=False,
            token=False,
            max_length=8192,
            activation_fn=torch.nn.Identity(),
            model_kwargs={
                "dtype": torch.float32,
                "weights_only": True,
                "use_safetensors": True,
                "attn_implementation": "sdpa",
            },
        )
        self.model.eval()
        self.prompt = self.model.prompts["query"]
        self.processing = {"text": {"truncation": False}, "chat_template": {"truncation": False}}
        if (
            type(self.model[1]).__name__ != "LogitScore"
            or self.model.tokenizer.padding_side != "left"
        ):
            raise ValueError("RERANKER_INVALID")

    def score(self, question, texts):
        if not texts:
            return []
        if len(texts) > 20:
            raise ValueError("RERANK_INVALID")
        pairs = [(question, text) for text in texts]
        # Check each pair before padding a batch. Never silently truncate evidence.
        for pair in pairs:
            checkpoint()
            features = self.model.preprocess(
                [pair], prompt=self.prompt, processing_kwargs=self.processing
            )
            if int(features["attention_mask"].sum()) > 8192:
                raise QueryTooLongError("问题与证据超过重排模型上限")
        # One predict() over all pairs sorts them by character length (longest first)
        # and pads each batch of RERANK_BATCH. Forming the same batches here and
        # predicting them one at a time keeps every padded tensor, and so every
        # score, identical, while a cancellation checkpoint runs between batches.
        import numpy

        order = numpy.argsort([-(len(left) + len(right)) for left, right in pairs])
        interleave = getattr(self.model, "_interleave_sorted_indices", None)
        if getattr(self.model, "_can_flatten_inputs", lambda: False)() and interleave is not None:
            order = interleave(order)
        scores = [None] * len(pairs)
        for start in range(0, len(order), RERANK_BATCH):
            checkpoint()
            indices = [int(i) for i in order[start : start + RERANK_BATCH]]
            predicted = (
                self.model.predict(
                    [pairs[i] for i in indices],
                    prompt=self.prompt,
                    batch_size=RERANK_BATCH,
                    show_progress_bar=False,
                    processing_kwargs=self.processing,
                )
                .reshape(-1)
                .tolist()
            )
            if len(predicted) != len(indices):
                raise ValueError("RERANK_INVALID")
            for index, value in zip(indices, predicted, strict=True):
                scores[index] = value
        ranked_indices(scores, len(texts))
        return scores

    def close(self):
        self.model = None
