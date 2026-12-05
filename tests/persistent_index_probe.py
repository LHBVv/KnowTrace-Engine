"""Only synthetic vectors and records; real Chroma runs in this offline child."""

import hashlib
import json
import os
import sys
from pathlib import Path

from test_persistent_index import SyntheticEmbedding, make_snapshot

from kb_agent.retrieval.local_demo import DemoError, local_chroma_module
from kb_agent.retrieval.persistent import IndexStore
from kb_agent.storage.catalog import Catalog
from kb_agent.storage.database import StorageError


def main():
    mode, directory = sys.argv[1:]
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    # The dotenv mode gets its own working directory holding a .env; the reuse modes run
    # where there is none, as an engine container does.
    cwd = directory / ("dotenv-cwd" if mode == "dotenv" else "untrusted-cwd")
    cwd.mkdir(exist_ok=True)
    if mode == "dotenv":
        (cwd / ".env").write_text("ANONYMIZED_TELEMETRY=true\n", encoding="utf-8")
    os.chdir(cwd)
    # If the SDK used ambient backend settings, this invalid HTTP implementation would fail.
    os.environ["CHROMA_API_IMPL"] = "invalid.synthetic.HttpAPI"

    def reject_dotenv(event, args):
        if event == "open" and str(args[0]).endswith(".env"):
            raise RuntimeError("Unexpected dotenv read")

    sys.addaudithook(reject_dotenv)
    # Retrieval promises not to change the environment or the working directory.
    environment, working = dict(os.environ), Path.cwd()
    encoder = SyntheticEmbedding()
    if mode == "dotenv":
        try:
            local_chroma_module()
        except DemoError as exc:
            refused = str(exc)
        else:
            raise AssertionError("A dotenv in the working directory must refuse Chroma")
        repo = make_snapshot(directory, encoder)
        try:
            with IndexStore(directory).build(repo, encoder):
                pass
        except StorageError as exc:
            built = exc.code
        else:
            raise AssertionError("The index must not build next to a dotenv")
        assert dict(os.environ) == environment and Path.cwd() == working
        assert "chromadb" not in sys.modules
        print(json.dumps(dict(refused=refused, build=built)))
        return
    if mode == "build":
        repo = make_snapshot(directory, encoder)
    elif mode == "update":
        with Catalog(directory) as catalog:
            texts = [c["text"] for c in catalog.snapshot().chunks()]
        repo = make_snapshot(directory, encoder, texts + ["新增自编片段"], digest="b" * 64)
        encode = encoder.encode_documents

        def only_new(texts):
            assert texts == ["新增自编片段"], "Unchanged vectors must survive between processes"
            return encode(texts)

        encoder.encode_documents = only_new
    else:
        with Catalog(directory) as catalog:
            repo = catalog.snapshot()

        def forbid_document_embedding(texts):
            raise AssertionError("Document embeddings must be reused")

        encoder.encode_documents = forbid_document_embedding
    store = IndexStore(directory)
    progress = []
    store.progress = lambda *args: progress.append(args)
    with store.build(repo, encoder) if mode != "open" else store.open(repo, encoder) as index:
        assert dict(os.environ) == environment and Path.cwd() == working
        result = dict(
            corpus_id=index.corpus_id,
            reused=index.reused,
            dense_ids=[h.chunk_id for h in index.search("库存", 1)],
            keyword_ids=[h.chunk_id for h in index.keyword_search("AX-17", 1)],
            document_calls=encoder.document_calls,
            progress=progress,
        )
    ref = store._reference(index._spec)
    result["ref_sha256"] = hashlib.sha256(ref.read_bytes()).hexdigest()
    # Closing must release handles without deleting persistent collections.
    with store.open(repo, encoder) as reopened:
        assert reopened.search("库存", 1)[0].chunk_id == result["dense_ids"][0]
    assert dict(os.environ) == environment and Path.cwd() == working
    print(json.dumps(result))


if __name__ == "__main__":
    main()
