"""One pinned HTTPS exchange. No proxy, cookies, redirects, retries or debug logs.

Cancellation and deadlines are checked before and after blocking work. Socket
timeouts bound supported operations; DNS and HTTP header parsing may finish
after cancellation, so their late results are rejected by the shared control.
"""

import http.client
import ipaddress
import os
import re
import socket
import ssl
from dataclasses import dataclass, field
from urllib.parse import urlsplit, urlunsplit

from kb_agent.network.control import WebError
from kb_agent.network.policy import NetworkPolicyError, domains, host_permitted

API_HOST = "api.deepseek.com"
MAX_PAGE_BYTES = 2 * 1024 * 1024
MAX_SEARCH_BYTES = 256 * 1024


@dataclass(frozen=True, repr=False)
class Target:
    url: str
    host: str
    path: str


@dataclass(frozen=True, repr=False)
class WebResponse:
    status: int
    headers: dict = field(repr=False)
    body: bytes = field(repr=False)


def checked_url(value, allowed_hosts):
    try:
        if (
            type(value) is not str
            or not 1 <= len(value) <= 4096
            or not value.isascii()
            or any(ord(c) <= 32 or ord(c) == 127 for c in value)
            or "\\" in value
            or re.search(r"%(?:0[0-9a-f]|1[0-9a-f]|7f)", value, re.I)
        ):
            raise ValueError
        parsed = urlsplit(value)
        host = parsed.hostname
        if (
            parsed.scheme != "https"
            or not host
            or parsed.username is not None
            or parsed.password is not None
            or parsed.port not in (None, 443)
            or parsed.netloc.lower() not in (host, host + ":443")
            or not host_permitted(host, allowed_hosts)
        ):
            raise ValueError
        domains((host,))
        path = parsed.path or "/"
        canonical = urlunsplit(("https", host, path, parsed.query, ""))
        return Target(canonical, host, path + ("?" + parsed.query if parsed.query else ""))
    except (ValueError, TypeError, NetworkPolicyError):
        raise WebError("WEB_URL_DENIED") from None


def _public(address):
    try:
        ip = ipaddress.ip_address(address)
        return (
            ip.is_global
            and not getattr(ip, "is_site_local", False)
            and not ip.is_multicast
            and not ip.is_reserved
            and not ip.is_unspecified
            and not ip.is_loopback
            and not ip.is_link_local
            and not (
                isinstance(ip, ipaddress.IPv6Address)
                and (
                    ip.ipv4_mapped is not None
                    or ip.sixtofour is not None
                    or ip.teredo is not None
                    or ip in ipaddress.ip_network("64:ff9b::/96")
                    or ip in ipaddress.ip_network("64:ff9b:1::/48")
                )
            )
        )
    except ValueError:
        return False


def resolve_public(host, *, resolver=None):
    try:
        resolver = socket.getaddrinfo if resolver is None else resolver
        rows = resolver(
            host, 443, family=socket.AF_UNSPEC, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP
        )
        if not rows or len(rows) > 64:
            raise ValueError
        for family, kind, protocol, _, address in rows:
            if (
                family not in (socket.AF_INET, socket.AF_INET6)
                or kind != socket.SOCK_STREAM
                or protocol != socket.IPPROTO_TCP
                or address[1] != 443
                or not _public(address[0])
                or (family == socket.AF_INET6 and (len(address) != 4 or address[3] != 0))
            ):
                raise ValueError
        return tuple((row[0], row[4]) for row in rows)
    except (OSError, ValueError, TypeError, IndexError):
        raise WebError("WEB_DESTINATION_DENIED") from None


# Debian and the engine image; a fixed path, like the Windows stores, not a setting.
SYSTEM_CA_BUNDLE = "/etc/ssl/certs/ca-certificates.crt"


def _tls_context():
    # Explicit trust only: the Windows stores, or the system bundle at a fixed path (#21).
    # SSL_CERT_FILE/DIR and SSLKEYLOGFILE are never read, so the environment cannot add a root.
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.keylog_filename = None
    if hasattr(ssl, "enum_certificates"):
        purpose = ssl.Purpose.SERVER_AUTH.oid
        for store in ("CA", "ROOT"):
            for certificate, encoding, trust in ssl.enum_certificates(store):
                if encoding == "x509_asn" and (trust is True or purpose in trust):
                    context.load_verify_locations(cadata=certificate)
    elif os.path.isfile(SYSTEM_CA_BUNDLE):
        context.load_verify_locations(cafile=SYSTEM_CA_BUNDLE)
    if not context.get_ca_certs():
        raise WebError("WEB_TLS_UNAVAILABLE")
    context.set_alpn_protocols(["http/1.1"])
    return context


class _PinnedConnection(http.client.HTTPSConnection):
    def __init__(self, target, endpoint, control):
        context = _tls_context()
        super().__init__(target.host, 443, timeout=control.timeout(), context=context)
        self.endpoint, self.control = endpoint, control
        self.debuglevel = 0

    def connect(self):
        family, address = self.endpoint
        raw = socket.socket(family, socket.SOCK_STREAM, socket.IPPROTO_TCP)
        try:
            raw.settimeout(self.control.timeout())
            raw.connect(address)  # Numeric address: there is no second DNS resolution.
            peer = raw.getpeername()
            if ipaddress.ip_address(peer[0]) != ipaddress.ip_address(address[0]) or not _public(
                peer[0]
            ):
                raise WebError("WEB_DESTINATION_DENIED")
            self.control.check()
            raw.settimeout(self.control.timeout())
            self.sock = self._context.wrap_socket(raw, server_hostname=self.host)
            self.control.check()
        except BaseException:
            raw.close()
            if self.sock is not None:
                self.sock.close()
                self.sock = None
            raise


class HttpsTransport:
    # Page transport cannot send credentials. Only the provider subclass pins a POST URL.
    POST_URL = None

    def post_headers(self, credential):
        raise WebError("WEB_REQUEST_INVALID")

    def __init__(self, *, resolver=None, connection_factory=_PinnedConnection):
        self._resolver, self._factory = resolver, connection_factory

    def request(
        self,
        method,
        url,
        *,
        allowed_hosts,
        control,
        body=None,
        credential=None,
        max_bytes=MAX_PAGE_BYTES,
    ):
        target = checked_url(url, allowed_hosts)
        if type(max_bytes) is not int or not 0 < max_bytes <= MAX_PAGE_BYTES:
            raise WebError("WEB_BUDGET_INVALID")
        # Credentials and arbitrary request bodies may only reach this fixed endpoint.
        if method == "POST":
            if target.url != self.POST_URL or type(body) is not bytes or len(body) > 8192:
                raise WebError("WEB_REQUEST_INVALID")
            if type(credential) is not str or not re.fullmatch(r"[A-Za-z0-9_-]{1,512}", credential):
                raise WebError("WEB_CREDENTIAL_INVALID")
        elif method != "GET" or body is not None or credential is not None:
            raise WebError("WEB_REQUEST_INVALID")
        control.check()
        addresses = resolve_public(target.host, resolver=self._resolver)
        control.check()
        connection = response = None
        try:
            # One attempt only, even when DNS supplies multiple public addresses.
            connection = self._factory(target, addresses[0], control)
            connection.set_debuglevel(0)
            connection.connect()
            control.check()  # Last check before sending content.
            connection.sock.settimeout(control.timeout())
            headers = {
                "User-Agent": "KB-RAG/0.4",
                "Accept-Encoding": "identity",
                "Connection": "close",
            }
            if method == "POST":
                headers.update(self.post_headers(credential))
            connection.request(method, target.path, body=body, headers=headers)
            control.check()
            connection.sock.settimeout(control.timeout())
            response = connection.getresponse()
            pairs = response.getheaders()
            if len(pairs) > 100 or sum(len(k) + len(v) for k, v in pairs) > 32768:
                raise WebError("WEB_RESPONSE_INVALID")
            kept = {}
            for key, value in pairs:
                key = key.lower()
                if key in {
                    "location",
                    "content-type",
                    "content-encoding",
                    "content-length",
                    "transfer-encoding",
                }:
                    if key in kept:
                        raise WebError("WEB_RESPONSE_INVALID")
                    kept[key] = value
            length = kept.get("content-length")
            if length is not None and (not length.isdecimal() or int(length) > max_bytes):
                raise WebError("WEB_RESPONSE_TOO_LARGE")
            if "transfer-encoding" in kept and (
                kept["transfer-encoding"].lower() != "chunked" or length is not None
            ):
                raise WebError("WEB_RESPONSE_INVALID")
            payload = bytearray()
            while True:
                control.check()
                # HTTPConnection can detach a close-delimited socket after headers.
                connection.timeout = control.timeout()
                if connection.sock is not None:
                    connection.sock.settimeout(connection.timeout)
                chunk = response.read1(min(16384, max_bytes + 1 - len(payload)))
                if not chunk:
                    break
                payload.extend(chunk)
                if len(payload) > max_bytes:
                    raise WebError("WEB_RESPONSE_TOO_LARGE")
            control.check()
            if length is not None and len(payload) != int(length):
                raise WebError("WEB_RESPONSE_INVALID")
            return WebResponse(response.status, kept, bytes(payload))
        except (WebError, NetworkPolicyError):
            raise
        except (OSError, ValueError, http.client.HTTPException):
            control.check()
            raise WebError("WEB_TRANSPORT_FAILED") from None
        finally:
            if response is not None:
                response.close()
            if connection is not None:
                connection.close()
