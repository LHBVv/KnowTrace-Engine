"""Public evaluation retrieval observations, captured in-process under output/public-eval."""

import json
from contextlib import contextmanager

from kb_agent.evaluation.common import main_checkout
from kb_agent.evaluation.recording import write_json

EXECUTION = "public-execution-v1"


def public_output(root=None):
    return main_checkout(root) / "output" / "public-eval"


@contextmanager
def observed_retrieval(directory):
    """Make every retrieval service built for a library retriever save its ranked rows.

    Retrieval runs in-process now; the observer hook of RetrievalService is the one the
    frozen v0.4 child used, so observation files keep their shape (snapshot id, ranked
    candidates, selected rows) and the offline metrics read them unchanged.
    """
    from kb_agent.asset_verification import checked_path
    from kb_agent.retrieval import library
    from kb_agent.retrieval.service import RetrievalService

    directory = checked_path(directory)
    directory.mkdir(exist_ok=True)

    def observe(value):
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False)
        if len(encoded.encode()) > 2 * 1024 * 1024:
            raise ValueError("EVALUATION_RECORD_FAILED")
        write_json(directory / (value["snapshot_id"] + ".json"), value)

    class Service(RetrievalService):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs, observer=observe)

    original = library.RetrievalService
    library.RetrievalService = Service
    try:
        yield directory
    finally:
        library.RetrievalService = original
