"""Synthetic current-policy owner for isolated network session tests."""

from uuid import uuid4

from kb_agent.network.policy import NetworkPolicy, check_scope, make_scope


class ScopePolicy:
    def __init__(self, policy=None):
        self.configure(NetworkPolicy() if policy is None else policy)

    def configure(self, policy):
        self._policy, self._revision = policy, uuid4().hex

    def request(self, queries, **options):
        return make_scope(self._policy, self._revision, queries, **options)

    def check_current(self, scope):
        check_scope(self._policy, self._revision, scope)
