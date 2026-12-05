"""Request-scoped queries, budgets and handles under the current network policy."""

import math
import threading
from types import SimpleNamespace
from urllib.parse import urlsplit
from uuid import uuid4

from kb_agent.network.control import NetworkControl, WebError
from kb_agent.network.deepseek import SearchResponseError, validate_usage
from kb_agent.network.http import checked_url
from kb_agent.network.leads import validate_clue_diagnostics, validate_clues
from kb_agent.network.policy import NetworkPolicyError, NetworkScope, scope_for_batch
from kb_agent.network.provider import SearchHit, SearchResult
from kb_agent.network.snapshots import ID, SnapshotRef
from kb_agent.network.usage import RECEIPT_VERSION, usage_receipt


class NetworkSession:
    """An immutable request scope bound to a live policy owner.

    Constructors have no disk/network/credential side effects. Search and fetch
    retain their activity lease until blocking work returns and control is checked.
    """

    def __init__(
        self,
        batch,
        owner,
        *,
        backend,
        snapshots,
        seconds=60,
        clock=None,
        cancelled=None,
        deadline=None,
        run_id=None,
    ):
        if type(batch) is not NetworkScope:
            raise WebError("WEB_SCOPE_INVALID")
        owner.check_current(batch)
        self._batch = batch
        self._backend, self._snapshots = backend, snapshots
        options = dict(
            seconds=seconds,
            cancelled=cancelled,
            guard=lambda: owner.check_current(batch),
            deadline=deadline,
        )
        if clock is not None:
            options["clock"] = clock
        self._control = NetworkControl(**options)
        self._lock = threading.Lock()
        self._usage_lock = threading.Lock()
        self._usage = {}
        if run_id is not None and (type(run_id) is not str or not ID.fullmatch(run_id)):
            raise WebError("WEB_SCOPE_INVALID")
        self.run_id = uuid4().hex if run_id is None else run_id
        self._used, self._results, self._fetched = set(), {}, set()
        self._clues = {}
        self._clue_diagnostics = {}
        self._blocked_sources = {}
        self._fetch_count = 0
        self._published = []

    def planning_scope(self):
        self.check_current()
        return dict(
            source_mode=self._batch.source_mode,
            queries=[
                dict(query_id=f"Q{i + 1}", query=q) for i, q in enumerate(self._batch.queries)
            ],
            max_web_parents=2 if self._batch.source_mode == "local_first" else 3,
        )

    def check_current(self):
        self._control.check_permission()

    def constrain(self, deadline, cancelled):
        # Internal planner binding can only shorten the original I/O window.
        if (
            type(deadline) not in (int, float)
            or not math.isfinite(deadline)
            or not callable(cancelled)
        ):
            raise WebError("WEB_BUDGET_INVALID")
        self.check_current()
        previous = self._control.cancelled
        self._control.cancelled = lambda: previous() or cancelled()
        self._control.deadline = min(self._control.deadline, deadline)

    def cancel(self):
        self._control.stop()

    def _enter(self):
        self._control.check()
        if not self._lock.acquire(blocking=False):
            raise WebError("WEB_BUSY")
        try:
            self._control.check()
        except BaseException:
            self._lock.release()
            raise

    def search(self, query_id):
        self._enter()
        try:
            allowed = {f"Q{i + 1}": q for i, q in enumerate(self._batch.queries)}
            if type(query_id) is not str or query_id not in allowed:
                raise WebError("WEB_QUERY_HANDLE_INVALID")
            if query_id in self._used or len(self._used) >= self._batch.max_searches:
                raise WebError("WEB_SEARCH_LIMIT")
            self._used.add(query_id)
            self._record_usage(query_id, "unknown", None)
            try:
                result = self._backend.search(
                    allowed[query_id], scope_for_batch(self._batch), self._control
                )
            except SearchResponseError as exc:
                self._record_usage(
                    query_id, exc.diagnostics["usage_state"], exc.diagnostics["usage"]
                )
                raise
            if type(result) is SearchResult:
                try:
                    counters = validate_usage(result.usage)
                except ValueError:
                    self._record_usage(query_id, "invalid", None)
                    raise WebError("WEB_SEARCH_INVALID") from None
                self._record_usage(
                    query_id, "reported" if counters is not None else "unknown", counters
                )
            self._control.check()
            if type(result) is not SearchResult:
                raise WebError("WEB_SEARCH_INVALID")
            hits, clues = result.hits, validate_clues(result.clues)
            diagnostics = validate_clue_diagnostics(result.clue_diagnostics)
            if type(hits) is not tuple or len(hits) > 5:
                raise WebError("WEB_SEARCH_INVALID")
            normalized = []
            for hit in hits:
                if (
                    type(hit) is not SearchHit
                    or type(hit.title) is not str
                    or len(hit.title) > 1024
                ):
                    raise WebError("WEB_SEARCH_INVALID")
                url = checked_url(hit.url, scope_for_batch(self._batch)).url
                normalized.append((hit.title, url))
            self._control.check()
            output = []
            for title, url in normalized:
                handle = "W" + uuid4().hex
                self._results[handle] = url
                output.append(dict(result_id=handle, title=title, url=url))
            self._clues[query_id] = [
                dict(clue_id=f"H{self.run_id}_{query_id}_{i + 1}", text=text)
                for i, text in enumerate(clues)
            ]
            self._clue_diagnostics[query_id] = diagnostics
            self._blocked_sources[query_id] = [
                dict(host=urlsplit(hit.url).hostname, title=hit.title, url=hit.url)
                for hit in result.blocked_hits
            ]
            return output
        except (WebError, NetworkPolicyError):
            raise
        except Exception:
            self._control.check()
            raise WebError("WEB_SEARCH_FAILED") from None
        finally:
            self._lock.release()

    def _record_usage(self, query_id, state, counters):
        row = usage_receipt(
            dict(
                version=RECEIPT_VERSION,
                queries=[dict(query_id=query_id, usage_state=state, usage=counters)],
            )
        )["queries"][0]
        with self._usage_lock:
            self._usage[query_id] = row

    def usage_receipt(self):
        # No I/O, permission/content access or long search lock: even a failed or
        # cancelled question must be able to retain already accepted counters.
        with self._usage_lock:
            return usage_receipt(dict(version=RECEIPT_VERSION, queries=list(self._usage.values())))

    def search_clues(self, query_id):
        self.check_current()
        with self._lock:
            if query_id not in self._clues:
                raise WebError("WEB_QUERY_HANDLE_INVALID")
            return [dict(row) for row in self._clues[query_id]]

    def search_diagnostics(self, query_id):
        self.check_current()
        with self._lock:
            if query_id not in self._clue_diagnostics:
                raise WebError("WEB_QUERY_HANDLE_INVALID")
            value = self._clue_diagnostics[query_id]
            return dict(value) if value is not None else None

    def blocked_sources(self, query_id):
        self.check_current()
        with self._lock:
            if query_id not in self._blocked_sources:
                raise WebError("WEB_QUERY_HANDLE_INVALID")
            return [dict(row) for row in self._blocked_sources[query_id]]

    def fetch(self, result_id):
        self._enter()
        try:
            if type(result_id) is not str or result_id not in self._results:
                raise WebError("WEB_RESULT_HANDLE_INVALID")
            url = self._results[result_id]
            if self._fetch_count >= 4 or url in self._fetched:
                raise WebError("WEB_FETCH_LIMIT")
            self._fetch_count += 1
            self._fetched.add(url)
            ref = self._backend.fetch(url, scope_for_batch(self._batch), self.run_id, self._control)
            if type(ref) is not SnapshotRef or ref.run_id != self.run_id:
                raise WebError("WEB_SNAPSHOT_INVALID")
            page = self._snapshots.load(ref, scope_for_batch(self._batch), self._control)
            if page.original_url != url:
                raise WebError("WEB_SNAPSHOT_INVALID")
            self._control.check()
            self._published.append(ref)
            return ref
        except (WebError, NetworkPolicyError):
            raise
        except Exception:
            self._control.check()
            raise WebError("WEB_PAGE_UNAVAILABLE") from None
        finally:
            self._lock.release()

    def history_dependencies(self):
        # Capture all successful searches/pages, including unselected observations.
        self.check_current()
        with self._lock:
            result = dict(
                urls=list(dict.fromkeys(self._results.values())), snapshots=list(self._published)
            )
        for ref in result["snapshots"]:
            self.read_snapshot(ref)
        self.check_current()
        return result

    def read_snapshot(self, ref):
        self.check_current()
        if type(ref) is not SnapshotRef or ref not in self._published:
            raise WebError("WEB_SNAPSHOT_INVALID")
        # Local immutable reads do not send requests or reset the 60-second I/O
        # budget. The planner/QA owns their overall time and cancellation budget.
        return self._snapshots.load(
            ref, scope_for_batch(self._batch), SimpleNamespace(check=self.check_current)
        )
