"""Cooperative cancellation checkpoints for long CPU work inside a retrieval call.

Retrieval entry points install a check for the duration of one call; code that runs
for seconds without returning (the reranker, batch by batch) calls ``checkpoint()``
between its steps. The check raises the caller's own cancellation or deadline error.
Outside an installed scope ``checkpoint()`` does nothing, so library code stays usable
from the CLI and the evaluation runner without any control object.
"""

from contextlib import contextmanager
from contextvars import ContextVar

_CHECK = ContextVar("kb_agent.retrieval.checkpoint", default=None)


@contextmanager
def checkpoints(check):
    """Make ``check`` the active checkpoint for the calling thread or task until exit."""
    token = _CHECK.set(check)
    try:
        yield
    finally:
        _CHECK.reset(token)


def checkpoint():
    """Run the active check, if any, so cooperative stops happen between work units."""
    check = _CHECK.get()
    if check is not None:
        check()
