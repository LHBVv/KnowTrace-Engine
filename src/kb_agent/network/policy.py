"""Explicit public-query policy, without credentials, files, DNS or model calls."""

import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from ipaddress import ip_address
from pathlib import Path

# Exchanges and statutory disclosure platforms by default (#21); news only ever gives leads.
DEFAULT_DOMAINS = ("www.cninfo.com.cn", "www.hkexnews.hk", "www.sse.com.cn", "www.szse.cn")
DOMAIN_PRESETS = (
    dict(
        id="china-disclosure",
        label="交易所与法定披露平台",
        domains=list(DEFAULT_DOMAINS),
    ),
    dict(
        id="china-public",
        label="中国公开政策与统计",
        domains=["www.gov.cn", "www.stats.gov.cn", "www.ndrc.gov.cn", "www.miit.gov.cn"],
    ),
    dict(
        id="international-public",
        label="国际公开统计与研究",
        domains=["www.worldbank.org", "www.oecd.org", "www.imf.org", "www.un.org"],
    ),
)
SOURCE_MODES = {"local_first", "balanced"}
_CREDENTIAL = re.compile(
    r"(?:api[ _-]?key|access[ _-]?token|password|authorization|密码|密钥)\s*[:=]"
    r"|\b(?:sk|tvly)-[a-z0-9_-]{8,}",
    re.IGNORECASE,
)
_PATH = re.compile(r"\b[a-z]:|\\|file\s*:|(?:^|\s)(?:/|~[\\/]|\.{1,2}[\\/])", re.IGNORECASE)


class NetworkPolicyError(ValueError):
    """Only fixed codes cross the API/log boundary, never rejected input."""

    def __init__(self, code):
        super().__init__(code)
        self.code = code


def _text(value, *, maximum, code):
    if type(value) is not str or not 0 < len(value) <= maximum:
        raise NetworkPolicyError(code)
    # Reject invisible/control characters before normalization, including newlines.
    if any(unicodedata.category(c).startswith("C") for c in value):
        raise NetworkPolicyError(code)
    text = " ".join(unicodedata.normalize("NFKC", value).split())
    if not text or len(text) > maximum:
        raise NetworkPolicyError(code)
    return text


@lru_cache(maxsize=1)
def _suffix_rules():
    """Bundled Mozilla PSL, including PRIVATE rules; never fetch at runtime.

    The source snapshot retains its MPL2 license, source URL, version and commit.
    Missing or malformed packaged data disables domain authorization.
    """
    try:
        text = Path(__file__).with_name("public_suffix_list.dat").read_text(encoding="utf-8")
        if not all(
            marker in text
            for marker in ("// ===BEGIN ICANN DOMAINS===", "// ===END PRIVATE DOMAINS===")
        ):
            raise ValueError
        exact, wildcard, exceptions = set(), set(), set()
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            bucket = (
                exceptions if line.startswith("!") else wildcard if line.startswith("*.") else exact
            )
            rule = line[1:] if line.startswith("!") else line[2:] if line.startswith("*.") else line
            bucket.add(rule.encode("idna").decode("ascii").lower())
        if len(exact) < 8000 or not wildcard or not exceptions:
            raise ValueError
        return frozenset(exact), frozenset(wildcard), frozenset(exceptions)
    except (OSError, ValueError, UnicodeError):
        raise NetworkPolicyError("WEB_POLICY_INVALID") from None


def _public_suffix(host):
    exact, wildcard, exceptions = _suffix_rules()
    labels = host.split(".")
    length = 1  # The PSL implicit '*' rule also covers unknown test TLDs.
    for index in range(len(labels)):
        suffix = ".".join(labels[index:])
        if suffix in exceptions:
            return ".".join(labels[index + 1 :])
        if suffix in exact:
            length = max(length, len(labels) - index)
        if index and suffix in wildcard:
            length = max(length, len(labels) - index + 1)
    return ".".join(labels[-length:])


def domains(values, *, allow_empty=False):
    if type(values) not in (tuple, list) or len(values) > 32:
        raise NetworkPolicyError("WEB_POLICY_INVALID")
    result = []
    for value in values:
        if type(value) is not str or not 1 < len(value) <= 253:
            raise NetworkPolicyError("WEB_POLICY_INVALID")
        host = value.lower()
        # These are DNS names, never URLs or wildcard expressions.
        if not host.isascii() or not re.fullmatch(
            r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
            r"(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)+",
            host,
        ):
            raise NetworkPolicyError("WEB_POLICY_INVALID")
        try:
            ip_address(host)
        except ValueError:
            pass
        else:
            raise NetworkPolicyError("WEB_POLICY_INVALID")
        if host.endswith((".localhost", ".local", ".internal")) or host.rsplit(".", 1)[1].isdigit():
            raise NetworkPolicyError("WEB_POLICY_INVALID")
        if host == _public_suffix(host):
            raise NetworkPolicyError("WEB_POLICY_INVALID")
        if host in result:
            raise NetworkPolicyError("WEB_POLICY_INVALID")
        result.append(host)
    if not result and not allow_empty:
        raise NetworkPolicyError("WEB_POLICY_INVALID")
    return tuple(sorted(result))


def _within(host, root):
    return host == root or host.endswith("." + root)


def domain_scope(value):
    """Validate an explicit scope; legacy tuples/lists retain exact-host access."""
    if type(value) is not dict:
        return domains(value)
    if set(value) != {"domains", "include_subdomains", "denied_domains", "temporary_domains"}:
        raise NetworkPolicyError("WEB_POLICY_INVALID")
    if type(value["include_subdomains"]) is not bool:
        raise NetworkPolicyError("WEB_POLICY_INVALID")
    selected = domains(value["domains"], allow_empty=True)
    denied = domains(value["denied_domains"], allow_empty=True)
    temporary = domains(value["temporary_domains"], allow_empty=True)
    if not selected and not temporary:
        raise NetworkPolicyError("WEB_POLICY_INVALID")
    return dict(
        domains=list(selected),
        include_subdomains=value["include_subdomains"],
        denied_domains=list(denied),
        temporary_domains=list(temporary),
    )


def host_permitted(host, scope):
    """Match whole DNS labels; every deny also excludes its descendants."""
    host = domains([host])[0]
    scope = domain_scope(scope)
    if type(scope) is tuple:
        return host in scope
    if any(_within(host, blocked) for blocked in scope["denied_domains"]):
        return False
    if host in scope["temporary_domains"]:
        return True
    return any(
        _within(host, root) if scope["include_subdomains"] else host == root
        for root in scope["domains"]
    )


def scope_for_batch(batch):
    """Resolve the immutable request's exact or hierarchical domain scope."""
    if not batch.include_subdomains and not batch.denied_domains and not batch.temporary_domains:
        return batch.domains
    return domain_scope(
        dict(
            domains=[host for host in batch.domains if host not in batch.temporary_domains],
            include_subdomains=batch.include_subdomains,
            denied_domains=batch.denied_domains,
            temporary_domains=batch.temporary_domains,
        )
    )


# The names a policy may choose; network.provider maps each to its implementation (#21).
SEARCH_PROVIDERS = ("deepseek",)


@dataclass(frozen=True)
class NetworkPolicy:
    enabled: bool = False
    provider: str = "deepseek"
    allowed_domains: tuple[str, ...] = DEFAULT_DOMAINS
    denied_domains: tuple[str, ...] = ()
    sensitive_terms: tuple[str, ...] = field(default=(), repr=False)
    include_subdomains: bool = False

    def __post_init__(self):
        if (
            type(self.enabled) is not bool
            or type(self.provider) is not str
            or self.provider not in SEARCH_PROVIDERS
            or type(self.include_subdomains) is not bool
        ):
            raise NetworkPolicyError("WEB_POLICY_INVALID")
        object.__setattr__(self, "allowed_domains", domains(self.allowed_domains))
        object.__setattr__(self, "denied_domains", domains(self.denied_domains, allow_empty=True))
        terms = self.sensitive_terms
        if type(terms) not in (tuple, list) or len(terms) > 256:
            raise NetworkPolicyError("WEB_POLICY_INVALID")
        normalized = tuple(
            _text(t, maximum=256, code="WEB_POLICY_INVALID").casefold().replace(" ", "")
            for t in terms
        )
        object.__setattr__(self, "sensitive_terms", tuple(sorted(set(normalized))))

    def check(self, queries, selected_domains, source_mode, *, temporary_domains=()):
        if not self.enabled:
            raise NetworkPolicyError("WEB_DISABLED")
        if type(source_mode) is not str or source_mode not in SOURCE_MODES:
            raise NetworkPolicyError("WEB_MODE_INVALID")
        selected = domains(selected_domains)
        temporary = domains(temporary_domains, allow_empty=True)
        scope = dict(
            domains=self.allowed_domains,
            include_subdomains=self.include_subdomains,
            denied_domains=self.denied_domains,
            temporary_domains=temporary,
        )
        if any(not host_permitted(host, scope) for host in (*selected, *temporary)):
            raise NetworkPolicyError("WEB_DOMAIN_DENIED")
        if type(queries) not in (tuple, list) or not 1 <= len(queries) <= 2:
            raise NetworkPolicyError("WEB_QUERY_INVALID")
        normalized = []
        for query in queries:
            text = _text(query, maximum=256, code="WEB_QUERY_INVALID")
            folded = text.casefold().replace(" ", "")
            if (
                any(term in folded for term in self.sensitive_terms)
                or _CREDENTIAL.search(text)
                or _PATH.search(text)
            ):
                raise NetworkPolicyError("WEB_QUERY_BLOCKED")
            if text.casefold() in [q.casefold() for q in normalized]:
                raise NetworkPolicyError("WEB_QUERY_INVALID")
            normalized.append(text)
        return tuple(normalized), selected


@dataclass(frozen=True, repr=False)
class NetworkScope:
    policy_revision: str
    provider: str
    queries: tuple[str, ...]
    domains: tuple[str, ...]
    source_mode: str
    max_searches: int
    include_subdomains: bool = False
    denied_domains: tuple[str, ...] = ()
    temporary_domains: tuple[str, ...] = ()


def make_scope(
    policy,
    revision,
    queries,
    *,
    source_mode="local_first",
    selected_domains=None,
    temporary_domains=(),
):
    """Validate a request and detach its values from caller-owned containers."""
    if type(policy) is not NetworkPolicy:
        raise NetworkPolicyError("WEB_POLICY_INVALID")
    if type(revision) is not str or not re.fullmatch(r"[0-9a-f]{32}", revision):
        raise NetworkPolicyError("WEB_SCOPE_INVALID")
    selected = policy.allowed_domains if selected_domains is None else selected_domains
    temporary = domains(temporary_domains, allow_empty=True)
    queries, selected = policy.check(queries, selected, source_mode, temporary_domains=temporary)
    return NetworkScope(
        policy_revision=revision,
        provider=policy.provider,
        queries=queries,
        domains=selected,
        source_mode=source_mode,
        max_searches=len(queries),
        include_subdomains=policy.include_subdomains,
        denied_domains=policy.denied_domains,
        temporary_domains=temporary,
    )


def check_scope(policy, revision, scope):
    """Recheck current policy and the complete frozen request before use."""
    if type(scope) is not NetworkScope:
        raise NetworkPolicyError("WEB_SCOPE_INVALID")
    if scope.policy_revision != revision:
        raise NetworkPolicyError("WEB_POLICY_CHANGED")
    current = make_scope(
        policy,
        revision,
        scope.queries,
        source_mode=scope.source_mode,
        selected_domains=scope.domains,
        temporary_domains=scope.temporary_domains,
    )
    if (
        scope != current
        or type(scope.max_searches) is not int
        or type(scope.include_subdomains) is not bool
    ):
        raise NetworkPolicyError("WEB_SCOPE_INVALID")
