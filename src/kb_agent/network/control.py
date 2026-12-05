"""Cooperative network cancellation, deadlines and public failure codes."""

import math
import threading
import time

NETWORK_ERRORS = frozenset(
    {
        "WEB_BUDGET_INVALID",
        "WEB_CANCELLED",
        "WEB_TIMEOUT",
        "WEB_CREDENTIAL_INVALID",
        "WEB_CREDENTIAL_UNAVAILABLE",
        "WEB_CREDENTIAL_REJECTED",
        "WEB_STORAGE_FAILED",
        "WEB_DESTINATION_DENIED",
        "WEB_REQUEST_INVALID",
        "WEB_RESPONSE_INVALID",
        "WEB_RESPONSE_TOO_LARGE",
        "WEB_TLS_UNAVAILABLE",
        "WEB_TRANSPORT_FAILED",
        "WEB_URL_DENIED",
        "WEB_CONTENT_UNSUPPORTED",
        "WEB_ENCODING_UNSUPPORTED",
        "WEB_PAGE_EMPTY",
        "WEB_PAGE_INVALID",
        "WEB_PAGE_UNAVAILABLE",
        "WEB_REDIRECT_DENIED",
        "WEB_SEARCH_FAILED",
        "WEB_SEARCH_INVALID",
        "WEB_SEARCH_NO_SOURCES",
        "WEB_SEARCH_TOOL_FAILED",
        "WEB_SERVICE_LIMIT",
        "WEB_SNAPSHOT_INVALID",
        "WEB_LOCAL_LIMIT",
        "WEB_USAGE_UNAVAILABLE",
        "WEB_WORKER_FAILED",  # Retained for older persisted failure records.
    }
)


class WebError(ValueError):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


class NetworkControl:
    def __init__(
        self, *, seconds=60, clock=time.monotonic, cancelled=None, guard=None, deadline=None
    ):
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or not 0 < seconds <= 60:
            raise WebError("WEB_BUDGET_INVALID")
        self.clock, self.deadline = clock, clock() + seconds
        if deadline is not None:
            if type(deadline) not in (int, float) or not math.isfinite(deadline):
                raise WebError("WEB_BUDGET_INVALID")
            self.deadline = min(self.deadline, deadline)
        self.cancelled = cancelled or (lambda: False)
        self.guard = guard or (lambda: None)
        self._stop = threading.Event()

    def stop(self):
        self._stop.set()

    def check_permission(self):
        # Cached evidence remains usable after the network I/O window expires,
        # but cancellation and policy revocation still invalidate the request.
        if self._stop.is_set() or self.cancelled():
            raise WebError("WEB_CANCELLED")
        self.guard()

    def check(self):
        self.check_permission()
        if self.clock() >= self.deadline:
            raise WebError("WEB_TIMEOUT")

    def timeout(self):
        self.check()
        return min(5.0, max(0.001, self.deadline - self.clock()))
