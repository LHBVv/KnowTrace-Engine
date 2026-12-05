"""Per-run immutable web evidence, separate from the library and run JSON."""

import base64
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from uuid import uuid4

from kb_agent.network.control import WebError
from kb_agent.network.files import FILE_LOCK, checked, read, write
from kb_agent.network.http import checked_url
from kb_agent.network.pages import EXTRACTOR_VERSION, MAX_TEXT_BYTES, PageSnapshot, extract
from kb_agent.network.policy import NetworkPolicyError

MAX_SNAPSHOT_BYTES = 3 * 1024 * 1024
ID = re.compile(r"[0-9a-f]{32}\Z")


@dataclass(frozen=True)
class SnapshotRef:
    run_id: str
    snapshot_id: str
    sha256: str


class SnapshotStore:
    def __init__(self, directory):
        self._root = checked(directory)

    def _run(self, run_id):
        if type(run_id) is not str or not ID.fullmatch(run_id):
            raise WebError("WEB_SNAPSHOT_INVALID")
        return checked(self._root / run_id)

    def _path(self, run_id, identifier):
        if type(identifier) is not str or not ID.fullmatch(identifier):
            raise WebError("WEB_SNAPSHOT_INVALID")
        return checked(self._run(run_id) / (identifier + ".json"))

    @staticmethod
    def _validate(page, allowed_domains):
        if (
            type(page) is not PageSnapshot
            or type(page.truncated) is not bool
            or type(page.text) is not str
            or type(page.raw) is not bytes
            or page.extractor_version != EXTRACTOR_VERSION
        ):
            raise WebError("WEB_SNAPSHOT_INVALID")
        checked_url(page.original_url, allowed_domains)
        checked_url(page.final_url, allowed_domains)
        stamp = datetime.fromisoformat(page.fetched_at)
        if stamp.utcoffset() is None or stamp.utcoffset().total_seconds() != 0:
            raise WebError("WEB_SNAPSHOT_INVALID")
        if len(page.text.encode("utf-8")) > MAX_TEXT_BYTES:
            raise WebError("WEB_SNAPSHOT_INVALID")
        text, truncated, charset = extract(page.raw, page.content_type, page.content_encoding)
        if (text, truncated, charset) != (page.text, page.truncated, page.charset):
            raise WebError("WEB_SNAPSHOT_INVALID")

    def save(self, run_id, page, allowed_domains, control):
        try:
            control.check()
            self._validate(page, allowed_domains)
            identifier = uuid4().hex
            value = asdict(page)
            value["raw"] = base64.b64encode(page.raw).decode("ascii")
            record = dict(
                version=1,
                run_id=run_id,
                snapshot_id=identifier,
                page=value,
                text_sha256=hashlib.sha256(page.text.encode()).hexdigest(),
                raw_sha256=hashlib.sha256(page.raw).hexdigest(),
            )
            raw = json.dumps(record, ensure_ascii=False, allow_nan=False).encode("utf-8")
            if len(raw) > MAX_SNAPSHOT_BYTES:
                raise WebError("WEB_SNAPSHOT_INVALID")
            with FILE_LOCK:
                path = self._path(run_id, identifier)
                control.check()
                write(path, raw, immutable=True)
            control.check()
            return SnapshotRef(run_id, identifier, hashlib.sha256(raw).hexdigest())
        except (WebError, NetworkPolicyError):
            raise
        except (OSError, ValueError, TypeError, AttributeError):
            raise WebError("WEB_SNAPSHOT_INVALID") from None

    def load(self, ref, allowed_domains, control):
        try:
            control.check()
            if type(ref) is not SnapshotRef:
                raise ValueError
            with FILE_LOCK:
                raw = read(self._path(ref.run_id, ref.snapshot_id), MAX_SNAPSHOT_BYTES)
            if hashlib.sha256(raw).hexdigest() != ref.sha256:
                raise ValueError
            record = json.loads(raw)
            if (
                type(record["version"]) is not int
                or record["version"] != 1
                or record["run_id"] != ref.run_id
                or record["snapshot_id"] != ref.snapshot_id
            ):
                raise ValueError
            fields = record["page"]
            fields["raw"] = base64.b64decode(fields["raw"], validate=True)
            page = PageSnapshot(**fields)
            self._validate(page, allowed_domains)
            if (
                record["text_sha256"] != hashlib.sha256(page.text.encode()).hexdigest()
                or record["raw_sha256"] != hashlib.sha256(page.raw).hexdigest()
            ):
                raise ValueError
            control.check()
            return page
        except (WebError, NetworkPolicyError):
            raise
        except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
            raise WebError("WEB_SNAPSHOT_INVALID") from None

    def delete_run(self, run_id):
        # Explicit only; never recursively delete an arbitrary or computed directory.
        try:
            with FILE_LOCK:
                directory = self._run(run_id)
                if not directory.exists():
                    return
                targets = list(directory.iterdir())
                if any(not ID.fullmatch(p.stem) or p.suffix != ".json" for p in targets):
                    raise WebError("WEB_STORAGE_FAILED")
                for path in targets:
                    checked(path)
                    if not path.is_file():
                        raise WebError("WEB_STORAGE_FAILED")
                for path in targets:
                    checked(path).unlink()
                checked(directory).rmdir()
        except WebError:
            raise
        except (OSError, ValueError):
            raise WebError("WEB_STORAGE_FAILED") from None
