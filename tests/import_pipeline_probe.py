"""Synthetic import/checkpoint/index recovery, each mode in a fresh child."""

import json
import sys
from pathlib import Path

from test_import_pipeline import ImportEmbedding

from kb_agent.config import LocalSettings
from kb_agent.ingestion.import_pipeline import ImportRunner
from kb_agent.retrieval.persistent import IndexStore
from kb_agent.storage.catalog import Catalog


def main():
    mode, raw_root = sys.argv[1:]
    root = Path(raw_root)
    source = root / "self-authored"
    source.mkdir(exist_ok=True)
    settings = LocalSettings(data_dir=root / "home")
    encoder = ImportEmbedding()
    with Catalog(settings.data_dir, initialize=mode == "fail-index") as catalog:
        runner = ImportRunner(catalog, settings, encoder)
        if mode == "fail-index":
            (source / "fixture.txt").write_text("库存 AX-17 自编内容。", encoding="utf-8")
            job_id = runner.jobs.create(source, ["fixture.txt"], runner.spec)
            (root / "job.json").write_text(json.dumps(job_id), encoding="utf-8")

            class FailIndex:
                def build(self, *args):
                    raise RuntimeError("Synthetic index interruption")

            runner.indexes = FailIndex()
        else:
            job_id = json.loads((root / "job.json").read_text(encoding="utf-8"))

            def no_parse(*args, **kwargs):
                raise AssertionError("Already published file parsed again")

            runner.parser = no_parse
        status = runner.run(job_id)
        result = {k: status[k] for k in ("state", "attempts", "counts")}
        result["chunk_calls"] = encoder.chunk_calls
        if mode == "resume":
            with IndexStore(settings.data_dir).open(catalog.snapshot(), encoder) as index:
                result["dense_matches_keyword"] = (
                    index.search("库存", 1)[0].chunk_id
                    == index.keyword_search("AX-17", 1)[0].chunk_id
                )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
