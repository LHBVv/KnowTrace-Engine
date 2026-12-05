"""Network policy owner, atomic request admission and live scope revocation."""

import threading
from copy import deepcopy
from dataclasses import asdict
from uuid import uuid4

from kb_agent.network.backend import NetworkBackend
from kb_agent.network.control import WebError
from kb_agent.network.credentials import DEFAULT_KEY_ENV, EnvCredential
from kb_agent.network.files import checked
from kb_agent.network.policy import DOMAIN_PRESETS, NetworkPolicy, check_scope, make_scope
from kb_agent.network.session import NetworkSession
from kb_agent.network.settings import NetworkSettings
from kb_agent.network.snapshots import ID, SnapshotRef, SnapshotStore


def capabilities(available, *, network_qa=False):
    return dict(settings=available, network_qa=available and network_qa)


class NetworkLease:
    def __init__(self, service, batch, control):
        self._service, self._qa, self._batch = service, control, batch
        root = service._directory
        self._backend = NetworkBackend(
            credential_env=service._credentials.env_name,
            usage=root / "usage",
            snapshots=root / "snapshots",
            provider=batch.provider,
        )
        self.session = NetworkSession(
            batch,
            service,
            backend=self._backend,
            snapshots=SnapshotStore(root / "snapshots"),
            run_id=control.identifier,
            deadline=control.deadline,
            cancelled=control.cancelled,
        )
        self._lock = threading.Lock()
        self._closed = False

    def revoke(self):
        self.session.cancel()
        self._qa.cancel()

    def close(self):
        # Never hold the service's short admission/configuration lock during I/O.
        with self._lock:
            if self._closed:
                return
            self.session.cancel()
            self._backend.close()
            self._closed = True

    def begin_commit(self):
        # Configuration/revocation and the terminal decision share lock order:
        # service -> request. No I/O is performed while holding these locks.
        with self._service._lock:
            self._qa.check()
            self._service._check()
            if not self._closed or self._backend.active or not self._service._valid:
                raise WebError("WEB_SCOPE_INVALID")
            self._service.check_current(self._batch)
            self._qa._claim_commit()

    def release(self):
        # Keep the QA cancellation target registered through the terminal decision,
        # including the gap between finishing network work and begin_commit.
        if self._closed and not self._backend.active:
            self._service.release(self)


class HistoricalReader:
    """One read's policy revision, independent of old leases and credentials."""

    def __init__(self, service, run_id, *, recheck_settings=False):
        self._service, self._run_id = service, run_id
        self._recheck_settings = recheck_settings
        with service._lock:
            if type(run_id) is not str or not ID.fullmatch(run_id):
                raise WebError("WEB_ACCESS_BLOCKED")
            self._revision = service._revision
            policy = service._policy
            self._domains = dict(
                domains=list(policy.allowed_domains),
                include_subdomains=policy.include_subdomains,
                denied_domains=list(policy.denied_domains),
                temporary_domains=[],
            )
            self.check()
        self._snapshots = SnapshotStore(service._directory / "snapshots")

    def check(self):
        with self._service._lock:
            owner = self._service
            if self._recheck_settings:
                # An independent history reader has no live owner's revision signals.
                # Re-read only public settings at each boundary, never a key.
                try:
                    if owner._settings.read() != owner._policy:
                        raise ValueError
                except Exception:
                    raise WebError("WEB_ACCESS_BLOCKED") from None
            if (
                owner._closed
                or not owner._valid
                or not owner._policy.enabled
                or owner._revision != self._revision
            ):
                raise WebError("WEB_ACCESS_BLOCKED")

    def check_url(self, url):
        from kb_agent.network.http import checked_url

        self.check()
        try:
            checked_url(url, self._domains)
        except Exception:
            raise WebError("WEB_ACCESS_BLOCKED") from None
        self.check()

    def read_snapshot(self, ref):
        self.check()
        if type(ref) is not SnapshotRef or ref.run_id != self._run_id:
            raise WebError("WEB_ACCESS_BLOCKED")
        try:
            page = self._snapshots.load(ref, self._domains, self)
        except Exception:
            raise WebError("WEB_ACCESS_BLOCKED") from None
        self.check()
        return page


class NetworkService:
    def __init__(self, directory, *, key_env=DEFAULT_KEY_ENV):
        self._directory = checked(directory)
        self._settings = NetworkSettings(directory)
        self._credentials = EnvCredential(key_env)
        self._valid = True
        try:
            self._policy = self._settings.read()
        except WebError:
            self._policy, self._valid = NetworkPolicy(), False
        self._lock = threading.RLock()
        self._revision = uuid4().hex
        self._leases = set()
        self._closed = False

    def _check(self, revision=None):
        if self._closed:
            raise WebError("WEB_SETTINGS_UNAVAILABLE")
        if revision is not None and revision != self._revision:
            raise WebError("WEB_SETTINGS_STALE")

    def historical_reader(self, run_id):
        # No network process, quota charge or credential read.
        return HistoricalReader(self, run_id)

    def save_process(self, control, run):
        from kb_agent.network.process import ProcessStore

        with self._lock:
            self._check()
            if not any(
                lease._qa is control and lease.session is control.network_session
                for lease in self._leases
            ):
                raise WebError("WEB_SCOPE_INVALID")
        return ProcessStore(self._directory / "process").save(run, control.network_session)

    def read_process(self, run, reader, *, access=True):
        from kb_agent.network.process import ProcessStore

        return ProcessStore(self._directory / "process").load(run, reader, access=access)

    def state(self):
        with self._lock:
            self._check()
            return dict(
                capabilities=capabilities(True),
                revision=self._revision,
                settings_valid=self._valid,
                policy=asdict(self._policy),
                credential_configured=self._credentials.configured(),
                default_mode="local_only",
                domain_presets=deepcopy(list(DOMAIN_PRESETS)),
            )

    def _revoke(self):
        self._revision = uuid4().hex
        for lease in tuple(self._leases):
            lease.revoke()

    def configure(self, revision, policy):
        with self._lock:
            self._check(revision)
            self._revoke()
            self._settings.save(policy)
            self._policy, self._valid = policy, True
            return self.state()

    def check_current(self, scope):
        with self._lock:
            self._check()
            if not self._valid:
                raise WebError("WEB_SETTINGS_UNAVAILABLE")
            check_scope(self._policy, self._revision, scope)

    def submit(self, queries, *, source_mode, selected_domains, temporary_domains=(), submit):
        # The callback only performs short synchronous task admission.
        with self._lock:
            self._check()
            if not self._valid:
                raise WebError("WEB_SETTINGS_UNAVAILABLE")
            if not self._policy.enabled:
                raise WebError("WEB_DISABLED")
            if not self._credentials.configured():
                # Presence only; value access happens when the search is sent.
                raise WebError("WEB_CREDENTIAL_MISSING")
            scope = make_scope(
                self._policy,
                self._revision,
                queries,
                source_mode=source_mode,
                selected_domains=selected_domains,
                temporary_domains=temporary_domains,
            )
            return submit(scope)

    def attach(self, batch, control):
        with self._lock:
            self._check()
            lease = NetworkLease(self, batch, control)
            control.attach_network(lease)
            self._leases.add(lease)

    def release(self, lease):
        with self._lock:
            self._leases.discard(lease)

    def close(self):
        with self._lock:
            self._closed = True
            self._revoke()
            leases = tuple(self._leases)
        failed = False
        for lease in leases:
            try:
                lease.close()
            except Exception:
                failed = True
        if failed:
            raise WebError("WEB_CLEANUP_FAILED")


class StoredHistoryAccess:
    """Independent read-only history calls without live network admission."""

    def __init__(self, directory):
        self._service = NetworkService(directory)

    def historical_reader(self, run_id):
        return HistoricalReader(self._service, run_id, recheck_settings=True)

    def read_process(self, run, reader, *, access=True):
        return self._service.read_process(run, reader, access=access)
