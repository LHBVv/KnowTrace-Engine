"""Public-query validation and immutable scopes, without network traffic."""

import socket
import sys
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from network_scope_helpers import ScopePolicy

from kb_agent.network.policy import (
    DEFAULT_DOMAINS,
    NetworkPolicy,
    NetworkPolicyError,
    host_permitted,
    scope_for_batch,
)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Network I/O must not occur in request scope validation")

    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)


@pytest.fixture
def store():
    return ScopePolicy(NetworkPolicy(enabled=True))


def assert_code(code, function):
    with pytest.raises(NetworkPolicyError) as exc:
        function()
    assert exc.value.code == code
    assert str(exc.value) == code


def test_disabled_default():
    assert_code("WEB_DISABLED", lambda: ScopePolicy().request(["公开统计"]))


def test_request_scope_is_normalized_detached_and_immutable(store):
    queries = ["  中国　公开统计  2025 ", "公开政策"]
    selected = list(DEFAULT_DOMAINS)
    scope = store.request(queries, source_mode="balanced", selected_domains=selected)
    queries[0] = "changed"
    selected.append("other.example")
    assert scope.queries == ("中国 公开统计 2025", "公开政策")
    assert scope.domains == DEFAULT_DOMAINS
    assert scope.source_mode == "balanced" and scope.max_searches == 2
    with pytest.raises(FrozenInstanceError):
        scope.queries = ("修改",)
    assert "公开统计" not in repr(scope)


@pytest.mark.parametrize(
    "queries",
    [
        [],
        [""],
        ["   "],
        [1],
        "公开统计",
        ["甲", "乙", "丙"],
        ["A", "a"],
        ["甲" * 257],
        ["公开\n统计"],
        ["公开\x00统计"],
        ["公开\u200b统计"],
    ],
)
def test_bad_query_shapes(store, queries):
    assert_code("WEB_QUERY_INVALID", lambda: store.request(queries))


@pytest.mark.parametrize(
    "query",
    [
        "合成客户 公开统计",
        "合 成 客 户 公开统计",
        "ＳＹＮＴＨＥＴＩＣ统计",
        "C:\\private\\notes",
        "C:synthetic/notes",
        "\\synthetic\\notes",
        "/synthetic/notes",
        "../synthetic/notes",
        "~/synthetic/notes",
        "file:///private/notes",
        "\\\\server\\share",
        "api_key=synthetic-value",
        "ＡＰＩ＿ＫＥＹ＝synthetic-value",
        "password:sample",
        "密钥：sample",
        "tvly-synthetic123456",
    ],
)
def test_sensitive_or_path_inputs_are_blocked_without_echo(query):
    policy = NetworkPolicy(enabled=True, sensitive_terms=("合成客户", "Synthetic"))
    assert_code("WEB_QUERY_BLOCKED", lambda: ScopePolicy(policy).request([query]))
    assert "合成客户" not in repr(policy)


@pytest.mark.parametrize(
    "values",
    [
        (),
        "www.cninfo.com.cn",
        ["*.gov.cn"],
        ["https://www.cninfo.com.cn"],
        ["www.cninfo.com.cn/path"],
        ["127.0.0.1"],
        ["127.1"],
        ["localhost"],
        ["a.local"],
        ["a.internal"],
        ["www.cninfo.com.cn:443"],
        ["user@www.cninfo.com.cn"],
        ["www.cninfo.com.cn."],
        ["www.政府.cn"],
        ["www.cninfo.com.cn", "WWW.CNINFO.COM.CN"],
        [True],
        ["a.example"] * 33,
    ],
)
def test_domain_config_validation(values):
    assert_code("WEB_POLICY_INVALID", lambda: NetworkPolicy(allowed_domains=values))


@pytest.mark.parametrize(
    "selected",
    [
        ["child.www.cninfo.com.cn"],
        ["www.cninfo.com.cn.attacker.example"],
        ["other.example"],
    ],
)
def test_exact_hosts_do_not_implicitly_allow_subdomains(store, selected):
    assert_code("WEB_DOMAIN_DENIED", lambda: store.request(["公开统计"], selected_domains=selected))


@pytest.mark.parametrize(
    "host",
    [
        "co.uk",
        "gov.cn",
        "github.io",
        "appspot.com",
        "azurewebsites.net",
        "foo.ck",
        "foo.kawasaki.jp",
    ],
)
def test_icann_private_and_wildcard_public_suffixes_cannot_be_trusted(host):
    assert_code("WEB_POLICY_INVALID", lambda: NetworkPolicy(allowed_domains=[host]))


@pytest.mark.parametrize("host", ["www.ck", "city.kawasaki.jp", "team.github.io", "example.co.uk"])
def test_psl_exceptions_and_individual_private_tenants_remain_valid(host):
    assert NetworkPolicy(allowed_domains=[host]).allowed_domains == (host,)


def test_explicit_hierarchy_matches_labels_and_preserves_old_exact_mode():
    policy = NetworkPolicy(
        enabled=True, allowed_domains=("example.co.uk",), include_subdomains=True
    )
    store = ScopePolicy(policy)
    batch = store.request(["公开统计"], selected_domains=["research.example.co.uk"])
    assert batch.include_subdomains is True
    scope = scope_for_batch(batch)
    assert host_permitted("research.example.co.uk", scope)
    assert host_permitted("latest.research.example.co.uk", scope)
    for host in ("example.co.uk", "badresearch.example.co.uk", "research.example.co.uk.evil.test"):
        assert not host_permitted(host, scope)
    assert not host_permitted("child.example.co.uk", ("example.co.uk",))
    assert_code(
        "WEB_DOMAIN_DENIED",
        lambda: store.request(["公开统计"], selected_domains=["other.co.uk"]),
    )


@pytest.mark.parametrize("hierarchy", [False, True])
def test_ancestor_deny_overrides_allowed_descendants_and_temporary_grants(hierarchy):
    policy = NetworkPolicy(
        enabled=True,
        allowed_domains=("safe.example.com", "child.blocked.example.com"),
        denied_domains=("blocked.example.com",),
        include_subdomains=hierarchy,
    )
    store = ScopePolicy(policy)
    for selected, temporary in (
        (["child.blocked.example.com"], []),
        (["safe.example.com"], ["child.blocked.example.com"]),
    ):
        assert_code(
            "WEB_DOMAIN_DENIED",
            lambda selected=selected, temporary=temporary: store.request(
                ["公开统计"], selected_domains=selected, temporary_domains=temporary
            ),
        )


def test_hierarchical_scope_cannot_bypass_a_nested_deny():
    store = ScopePolicy(
        NetworkPolicy(
            enabled=True,
            allowed_domains=("example.com",),
            denied_domains=("private.example.com",),
            include_subdomains=True,
        )
    )
    batch = store.request(["公开统计"])
    scope = scope_for_batch(batch)
    assert host_permitted("public.example.com", scope)
    assert not host_permitted("private.example.com", scope)
    assert not host_permitted("child.private.example.com", scope)
    assert host_permitted("notprivate.example.com", scope)


def test_temporary_host_is_exact_frozen_and_request_scoped(store):
    temporary = ["extra.example"]
    batch = store.request(["公开统计"], temporary_domains=temporary)
    temporary.append("forged.example")
    scope = scope_for_batch(batch)
    assert host_permitted("extra.example", scope)
    assert not host_permitted("child.extra.example", scope)
    assert not host_permitted("forged.example", scope)
    assert store.request(["公开统计"]).temporary_domains == ()
    assert_code(
        "WEB_DOMAIN_DENIED",
        lambda: store.request(["公开统计"], selected_domains=["extra.example"]),
    )


def test_temporary_grant_does_not_widen_with_hierarchy_and_policy_update_revokes_it():
    store = ScopePolicy(NetworkPolicy(enabled=True, include_subdomains=True))
    batch = store.request(["公开统计"], temporary_domains=["extra.example"])
    assert host_permitted("extra.example", scope_for_batch(batch))
    assert not host_permitted("child.extra.example", scope_for_batch(batch))
    store.configure(NetworkPolicy(enabled=True, include_subdomains=True))
    assert_code("WEB_POLICY_CHANGED", lambda: store.check_current(batch))


def test_deny_wins_and_allowed_subset_is_frozen():
    policy = NetworkPolicy(enabled=True, denied_domains=("www.cninfo.com.cn",))
    store = ScopePolicy(policy)
    assert_code("WEB_DOMAIN_DENIED", lambda: store.request(["公开统计"]))
    scope = store.request(["公开统计"], selected_domains=["WWW.SSE.COM.CN"])
    assert scope.domains == ("www.sse.com.cn",)


@pytest.mark.parametrize("mode", ["local_only", "automatic", None, True, ["local_first"]])
def test_local_or_unknown_mode_cannot_create_network_scope(store, mode):
    assert_code("WEB_MODE_INVALID", lambda: store.request(["公开统计"], source_mode=mode))


def test_policy_update_invalidates_existing_scope(store):
    scope = store.request(["公开统计"])
    store.check_current(scope)
    store.configure(NetworkPolicy(enabled=True, sensitive_terms=("统计",)))
    assert_code("WEB_POLICY_CHANGED", lambda: store.check_current(scope))
    assert_code("WEB_QUERY_BLOCKED", lambda: store.request(["公开统计"]))
    store.configure(NetworkPolicy())
    assert_code("WEB_DISABLED", lambda: store.request(["公开政策"]))


@pytest.mark.parametrize(
    "changes",
    [
        {"max_searches": 5},
        {"max_searches": True},
        {"include_subdomains": True},
        {"provider": "other"},
        {"queries": (" unnormalized ",)},
    ],
)
def test_modified_scope_cannot_expand_the_validated_request(store, changes):
    scope = store.request(["公开统计"])
    assert_code("WEB_SCOPE_INVALID", lambda: store.check_current(replace(scope, **changes)))


def test_invalid_scope_and_other_policy_instance_are_rejected(store):
    assert_code("WEB_SCOPE_INVALID", lambda: store.check_current({}))
    scope = store.request(["公开统计"])
    other = ScopePolicy(NetworkPolicy(enabled=True))
    assert_code("WEB_POLICY_CHANGED", lambda: other.check_current(scope))
