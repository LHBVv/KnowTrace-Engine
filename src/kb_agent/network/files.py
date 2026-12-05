"""Bounded local artifacts, explicit paths, no environment or directory discovery."""

import json
import math
import os
import threading
from pathlib import Path
from uuid import uuid4

from kb_agent.config import local_path
from kb_agent.network.control import WebError

FILE_LOCK = threading.RLock()


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("Duplicate JSON key")
        value[key] = item
    return value


def _reject_constant(_):
    raise ValueError("Non-finite JSON number")


def _finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite JSON number")
    return number


def strict_json(raw):
    """Parse a JSON value without duplicate object keys or non-finite numbers."""
    return json.loads(
        raw,
        object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
        parse_float=_finite_float,
    )


def read_json(path, maximum):
    """Read one bounded artifact through the same strict JSON boundary."""
    try:
        return strict_json(read(path, maximum))
    except (ValueError, TypeError, RecursionError):
        raise WebError("WEB_STORAGE_FAILED") from None


def checked(path):
    try:
        path = local_path(path, Path.cwd())
        if any(p.is_symlink() or p.is_junction() for p in (path, *path.parents)):
            raise ValueError
        return path
    except (ValueError, OSError):
        raise WebError("WEB_STORAGE_FAILED") from None


def read(path, maximum):
    try:
        with checked(path).open("rb") as stream:
            value = stream.read(maximum + 1)
        if len(value) > maximum:
            raise ValueError
        return value
    except (ValueError, OSError):
        raise WebError("WEB_STORAGE_FAILED") from None


def write(path, raw, *, immutable=False):
    temporary = None
    try:
        path = checked(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        checked(path)
        temporary = checked(path.with_name(uuid4().hex + ".tmp"))
        with temporary.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        checked(path)
        if immutable:
            # Atomic no-replace publication; failure leaves any existing artifact intact.
            if os.name == "nt":
                os.rename(temporary, path)  # Windows rename refuses an existing target.
            else:
                os.link(temporary, path)
        else:
            os.replace(temporary, path)
    except (ValueError, OSError):
        raise WebError("WEB_STORAGE_FAILED") from None
    finally:
        if temporary is not None:
            try:
                checked(temporary).unlink(missing_ok=True)
            except (WebError, OSError):
                pass
