"""Synchronous search and snapshot fetching under the caller's network control."""

import threading

from kb_agent.network.control import WebError
from kb_agent.network.credentials import DEFAULT_KEY_ENV, EnvCredential
from kb_agent.network.deepseek import SearchControl
from kb_agent.network.http import HttpsTransport
from kb_agent.network.pages import PageFetcher
from kb_agent.network.policy import NetworkPolicyError
from kb_agent.network.provider import SearchResult, create_provider
from kb_agent.network.snapshots import SnapshotStore
from kb_agent.network.usage import UsageLedger


class NetworkBackend:
    """One in-process operation at a time, with cooperative cancellation.

    Blocking DNS or socket work can outlive a cancellation request. Ownership
    remains active until that call returns; its late result is then rejected.
    """

    def __init__(
        self,
        *,
        usage,
        snapshots,
        credential_env=DEFAULT_KEY_ENV,
        search_provider=None,
        page_fetcher=None,
        provider="deepseek",
    ):
        self._credentials = EnvCredential(credential_env)
        self._usage = UsageLedger(usage)
        self._snapshots = SnapshotStore(snapshots)
        self._search = create_provider(provider) if search_provider is None else search_provider
        self._pages = PageFetcher(HttpsTransport()) if page_fetcher is None else page_fetcher
        self._lock = threading.Lock()
        self._closed, self._active = False, False
        self._control = None

    @property
    def active(self):
        with self._lock:
            return self._active

    def _check(self, control):
        if self._closed:
            raise WebError("WEB_CANCELLED")
        control.check()

    def _enter(self, control):
        self._check(control)
        with self._lock:
            if self._closed:
                raise WebError("WEB_CANCELLED")
            if self._active:
                raise WebError("WEB_BUSY")
            self._active, self._control = True, control
        try:
            self._check(control)
        except BaseException:
            self._leave()
            raise

    def _leave(self):
        with self._lock:
            self._active, self._control = False, None

    def search(self, query, allowed_domains, control):
        self._enter(control)
        credential = None
        try:
            self._check(control)
            credential = self._credentials.read_for_request()
            self._check(control)
            self._usage.reserve()
            self._check(control)
            result = self._search.search(query, allowed_domains, credential, SearchControl(control))
            self._check(control)
            if type(result) is not SearchResult:
                raise WebError("WEB_SEARCH_INVALID")
            return result
        except (WebError, NetworkPolicyError):
            raise
        except Exception:
            self._check(control)
            raise WebError("WEB_SEARCH_FAILED") from None
        finally:
            credential = None
            self._leave()

    def fetch(self, url, allowed_domains, run_id, control):
        self._enter(control)
        try:
            self._check(control)
            page = self._pages.fetch(url, allowed_domains, control)
            self._check(control)
            ref = self._snapshots.save(run_id, page, allowed_domains, control)
            self._check(control)
            return ref
        except (WebError, NetworkPolicyError):
            raise
        except Exception:
            self._check(control)
            raise WebError("WEB_PAGE_UNAVAILABLE") from None
        finally:
            self._leave()

    def close(self):
        # In-flight transports own their local connections until their finally
        # blocks run. Closing this owner never destroys those active resources.
        with self._lock:
            self._closed = True
            if self._control is not None:
                self._control.stop()
