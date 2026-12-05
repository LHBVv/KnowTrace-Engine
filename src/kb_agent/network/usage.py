"""Local UTC attempt counters, not the provider's account-wide billing ledger."""

import json
import sys
from contextlib import contextmanager
from datetime import UTC, datetime

from kb_agent.network.control import WebError
from kb_agent.network.files import FILE_LOCK, checked, read, write


@contextmanager
def _process_lock(path):
    """OS lock spans read/modify/replace, including independent network children."""
    path = checked(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with checked(path).open("a+b") as stream:
        if stream.seek(0, 2) == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield  # Closing the file releases the lock, also after process death.


class UsageLedger:
    def __init__(self, directory, *, now=None, daily=20, monthly=500):
        if (
            type(daily) is not int
            or not 1 <= daily <= 20
            or type(monthly) is not int
            or not 1 <= monthly <= 500
        ):
            raise WebError("WEB_BUDGET_INVALID")
        self._path = checked(checked(directory) / "search-usage.json")
        self._now = now or (lambda: datetime.now(UTC))
        self._daily, self._monthly = daily, monthly

    def reserve(self):
        """Persist before sending. Failed/unknown attempts are never refunded."""
        try:
            with FILE_LOCK, _process_lock(self._path.with_suffix(".lock")):
                stamp = self._now()
                if stamp.utcoffset() is None:
                    raise ValueError
                day = stamp.astimezone(UTC).date().isoformat()
                month = day[:7]
                daily = monthly = 0
                if checked(self._path).exists():
                    old = json.loads(read(self._path, 1024))
                    if (
                        set(old) != {"version", "day", "daily", "monthly"}
                        or type(old["version"]) is not int
                        or old["version"] != 1
                    ):
                        raise ValueError
                    old_day = datetime.strptime(old["day"], "%Y-%m-%d").date().isoformat()
                    if old_day != old["day"] or old_day > day:
                        raise ValueError
                    if (
                        any(
                            type(old[k]) is not int or not 0 <= old[k] <= 500
                            for k in ("daily", "monthly")
                        )
                        or old["daily"] > old["monthly"]
                    ):
                        raise ValueError
                    daily = old["daily"] if old_day == day else 0
                    monthly = old["monthly"] if old_day[:7] == month else 0
                if daily >= self._daily or monthly >= self._monthly:
                    raise WebError("WEB_LOCAL_LIMIT")
                write(
                    self._path,
                    json.dumps(
                        dict(version=1, day=day, daily=daily + 1, monthly=monthly + 1)
                    ).encode("ascii"),
                )
        except WebError:
            raise
        except (ValueError, TypeError, KeyError, OSError):
            raise WebError("WEB_USAGE_UNAVAILABLE") from None


RECEIPT_VERSION = "deepseek-usage-v1"


def usage_receipt(value):
    """Read-only numeric projection, independent of answer/history permissions."""
    from kb_agent.network.deepseek import validate_usage

    if type(value) is not dict or set(value) != {"version", "queries"}:
        raise ValueError("Invalid usage receipt")
    rows = value["queries"]
    if value["version"] != RECEIPT_VERSION or type(rows) is not list or len(rows) > 2:
        raise ValueError("Invalid usage receipt")
    seen, result = set(), []
    for row in rows:
        if type(row) is not dict or set(row) != {"query_id", "usage_state", "usage"}:
            raise ValueError("Invalid usage receipt")
        identifier, state = row["query_id"], row["usage_state"]
        if type(identifier) is not str or identifier not in {"Q1", "Q2"} or identifier in seen:
            raise ValueError("Invalid usage receipt")
        if type(state) is not str or state not in {"reported", "unknown", "invalid"}:
            raise ValueError("Invalid usage receipt")
        counters = validate_usage(row["usage"], enforce_limit=False)
        if (state == "reported") != (counters is not None):
            raise ValueError("Invalid usage receipt")
        seen.add(identifier)
        result.append(dict(query_id=identifier, usage_state=state, usage=counters))
    return dict(version=RECEIPT_VERSION, queries=result)
