"""Read-only verification of fixed public assets; no network or model imports."""

import hashlib
from pathlib import Path

from kb_agent.config import local_path
from kb_agent.retrieval_assets import RETRIEVAL_ASSETS


class AssetError(ValueError):
    """Only application-owned codes cross the CLI boundary."""


def checked_path(path):
    try:
        path = local_path(path, Path.cwd())
        if any(p.is_symlink() or p.is_junction() for p in (path, *path.parents)):
            raise ValueError
        return path
    except (OSError, ValueError):
        raise AssetError("ASSET_PATH_INVALID") from None


def digest(path):
    with checked_path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_file(path, size, expected):
    path = checked_path(path)
    if not path.is_file() or path.stat().st_size != size or digest(path) != expected:
        raise ValueError


def verify_retrieval_model(root, model, code, *, tokenizer_only=False):
    try:
        root = checked_path(root)
        files = RETRIEVAL_ASSETS[model]["files"]
        for name, (size, expected) in files.items():
            if tokenizer_only and name not in TOKENIZER_FILES:
                continue
            verify_file(root / name, size, expected)
        allowed = {Path(name).parts[0] for name in files} | {
            ".cache",
            ".gitattributes",
            "README.md",
            "LICENSE",
            "LICENSE.txt",
            "comparison-manifest.json",
            "download-manifest.json",
        }
        if model != "qwen3-reranker-0.6b":
            allowed.add("2_Normalize")
        if model != "qwen3-reranker-0.6b":
            allowed.add("2_Normalize")
        for path in root.iterdir():
            checked_path(path)
            if path.name not in allowed:
                raise ValueError
            if path.name == "2_Normalize" and not path.is_dir():
                raise ValueError
            if path.is_dir() and path.name != ".cache":
                expected = {Path(n).name for n in files if Path(n).parent == Path(path.name)}
                if {p.name for p in path.iterdir()} != expected:
                    raise ValueError
    except (OSError, ValueError, KeyError):
        raise AssetError(code) from None


def verify_embedding(settings):
    verify_retrieval_model(
        settings.embedding_model_dir, settings.embedding_model, "EMBEDDING_INVALID"
    )


# Transformers reads these files for the supported BGE and Qwen tokenizers.
# The pinned manifest selects the subset belonging to the configured model.
TOKENIZER_FILES = frozenset(
    {
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "sentencepiece.bpe.model",
        "merges.txt",
        "vocab.json",
    }
)


def verify_embedding_tokenizer(settings):
    verify_retrieval_model(
        settings.embedding_model_dir,
        settings.embedding_model,
        "EMBEDDING_INVALID",
        tokenizer_only=True,
    )


def verify_reranker(settings):
    verify_retrieval_model(settings.reranker_model_dir, "qwen3-reranker-0.6b", "RERANKER_INVALID")
