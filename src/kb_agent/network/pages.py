"""Bounded static-page fetch and text extraction. Extracted text is still untrusted."""

import codecs
import re
import zlib
from dataclasses import dataclass, field
from datetime import UTC, datetime
from html.parser import HTMLParser
from urllib.parse import urljoin

from kb_agent.network.control import WebError
from kb_agent.network.http import MAX_PAGE_BYTES, checked_url

MAX_TEXT_BYTES = 32 * 1024
EXTRACTOR_VERSION = "static-text-v1"
REDIRECTS = {301, 302, 303, 307, 308}


@dataclass(frozen=True, repr=False)
class PageSnapshot:
    original_url: str
    final_url: str
    fetched_at: str
    content_type: str
    content_encoding: str
    charset: str
    text: str = field(repr=False)
    raw: bytes = field(repr=False)
    truncated: bool = False
    extractor_version: str = EXTRACTOR_VERSION


def decoded_body(raw, encoding):
    if len(raw) > MAX_PAGE_BYTES:
        raise WebError("WEB_RESPONSE_TOO_LARGE")
    if encoding == "identity":
        return raw
    if encoding != "gzip":
        raise WebError("WEB_ENCODING_UNSUPPORTED")
    try:
        decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
        out = decoder.decompress(raw, MAX_PAGE_BYTES + 1)
        if len(out) > MAX_PAGE_BYTES or decoder.unconsumed_tail:
            raise WebError("WEB_RESPONSE_TOO_LARGE")
        if not decoder.eof or decoder.unused_data:
            raise WebError("WEB_PAGE_INVALID")
        return out
    except zlib.error:
        raise WebError("WEB_PAGE_INVALID") from None


class _Text(HTMLParser):
    HIDDEN = {"head", "script", "style", "noscript", "iframe", "object", "svg", "template", "form"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.hidden, self.parts, self.size, self.truncated, self.nodes = [], [], 0, False, 0

    def handle_starttag(self, tag, attrs):
        self.nodes += 1
        if self.nodes > 50000:
            raise WebError("WEB_PAGE_INVALID")
        if tag in self.HIDDEN:
            self.hidden.append(tag)

    def handle_endtag(self, tag):
        if self.hidden and tag == self.hidden[-1]:
            self.hidden.pop()

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_data(self, data):
        if self.hidden or self.truncated:
            return
        value = " ".join(data.split())
        if not value:
            return
        raw = (("\n" if self.parts else "") + value).encode("utf-8")
        left = MAX_TEXT_BYTES - self.size
        if len(raw) > left:
            raw = raw[:left]
            self.truncated = True
        value = raw.decode("utf-8", errors="ignore")
        self.parts.append(value)
        self.size += len(value.encode("utf-8"))


def extract(raw, content_type, encoding):
    data = decoded_body(raw, encoding)
    mime = content_type.split(";", 1)[0].strip().lower()
    if mime not in {"text/html", "text/plain"}:
        raise WebError("WEB_CONTENT_UNSUPPORTED")
    declared = re.search(r"charset\s*=\s*[\"']?([a-zA-Z0-9_-]+)", content_type, re.I)
    if declared is None and mime == "text/html":
        # Only charset declarations in meta tags, not arbitrary body strings.
        head = data[:4096].decode("ascii", errors="ignore")
        for tag in re.findall(r"<meta\b[^>]{0,1024}>", head, re.I):
            declared = re.search(r"charset\s*=\s*[\"']?([a-zA-Z0-9_-]+)", tag, re.I)
            if declared:
                break
    try:
        charset = codecs.lookup(declared.group(1) if declared else "utf-8-sig").name
        if charset not in {"utf-8", "utf-8-sig", "gb18030", "gbk", "gb2312", "ascii", "iso8859-1"}:
            raise LookupError
        text = data.decode(charset, errors="strict")
    except (LookupError, UnicodeError):
        raise WebError("WEB_ENCODING_UNSUPPORTED") from None
    parser = _Text()
    if mime == "text/plain":
        parser.handle_data(text)
    else:
        try:
            parser.feed(text)
            parser.close()
        except WebError:
            raise
        except Exception:
            raise WebError("WEB_PAGE_INVALID") from None
    result = "".join(parser.parts).strip()
    if not result:
        raise WebError("WEB_PAGE_EMPTY")
    return result, parser.truncated, charset


class PageFetcher:
    def __init__(self, transport, *, now=None):
        self._transport = transport
        self._now = now or (lambda: datetime.now(UTC))

    def fetch(self, url, allowed_domains, control):
        target = checked_url(url, allowed_domains)
        original = target.url
        seen = set()
        for redirect in range(4):
            control.check()
            if target.url in seen:
                raise WebError("WEB_REDIRECT_DENIED")
            seen.add(target.url)
            response = self._transport.request(
                "GET",
                target.url,
                allowed_hosts=allowed_domains,
                control=control,
                max_bytes=MAX_PAGE_BYTES,
            )
            if response.status in REDIRECTS:
                location = response.headers.get("location")
                if (
                    redirect == 3
                    or type(location) is not str
                    or not location
                    or len(location) > 4096
                    or not location.isascii()
                    or any(ord(c) <= 32 or ord(c) == 127 for c in location)
                    or "\\" in location
                    or re.search(r"%(?:0[0-9a-f]|1[0-9a-f]|7f)", location, re.I)
                ):
                    raise WebError("WEB_REDIRECT_DENIED")
                # Resolve relative locations; every new host/DNS/connection is rechecked.
                target = checked_url(urljoin(target.url, location), allowed_domains)
                continue
            if response.status != 200:
                raise WebError("WEB_PAGE_UNAVAILABLE")
            content_type = response.headers.get("content-type", "")
            encoding = response.headers.get("content-encoding", "identity").lower()
            text, truncated, charset = extract(response.body, content_type, encoding)
            control.check()
            return PageSnapshot(
                original,
                target.url,
                self._now().astimezone(UTC).isoformat(),
                content_type,
                encoding,
                charset,
                text,
                response.body,
                truncated,
            )
        raise WebError("WEB_REDIRECT_DENIED")
