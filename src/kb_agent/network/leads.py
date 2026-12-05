"""Bounded remote text fragments: unverified leads, never evidence or instructions."""

import re

from kb_agent.network.control import WebError

MAX_CLUES = 16
MAX_CLUE_BYTES = 2048
MAX_CLUES_BYTES = 8192


def validate_clue_diagnostics(value):
    """Only fixed labels and dropped-fragment counts, never remote text."""
    if value is None:
        return None
    if (
        type(value) is not dict
        or set(value) != {"failure_stage", "dropped_count", "dropped_bytes"}
        or type(value["failure_stage"]) is not str
        or value["failure_stage"] != "clue_limits"
        or type(value["dropped_count"]) is not int
        or not 1 <= value["dropped_count"] <= 2**31
        or type(value["dropped_bytes"]) is not int
        or not value["dropped_count"] <= value["dropped_bytes"] <= 2**31
    ):
        raise WebError("WEB_SEARCH_INVALID")
    return dict(value)


def bounded_clues(blocks):
    """Keep complete fragments in order; report every omitted fragment explicitly.

    A long remote summary does not invalidate independently validated sources.
    Oversized fragments are omitted intact; subsequent short fragments may fit.
    The strict validate_clues boundary still applies to the retained collection.
    """
    if type(blocks) not in (list, tuple) or any(type(text) is not str for text in blocks):
        raise WebError("WEB_SEARCH_INVALID")
    kept, total, dropped_count, dropped_bytes = [], 0, 0, 0
    for text in blocks:
        for value in re.split(r"[\r\n]+|(?<=[。！？])|(?<=[.!?])\s+", text):
            fragment = value.strip()
            if not fragment:
                continue
            size = len(fragment.encode("utf-8"))
            if size > MAX_CLUE_BYTES or len(kept) >= MAX_CLUES or total + size > MAX_CLUES_BYTES:
                dropped_count += 1
                dropped_bytes += size
                continue
            kept.append(fragment)
            total += size
    diagnostics = (
        dict(failure_stage="clue_limits", dropped_count=dropped_count, dropped_bytes=dropped_bytes)
        if dropped_count
        else None
    )
    return validate_clues(kept), validate_clue_diagnostics(diagnostics)


def validate_clues(values):
    if (
        type(values) not in (list, tuple)
        or len(values) > MAX_CLUES
        or any(
            type(text) is not str
            or not text.strip()
            or text != text.strip()
            or len(text.encode("utf-8")) > MAX_CLUE_BYTES
            for text in values
        )
        or sum(len(text.encode("utf-8")) for text in values) > MAX_CLUES_BYTES
    ):
        raise WebError("WEB_SEARCH_INVALID")
    return tuple(values)


def split_clues(blocks):
    """Keep sentence/line fragments verbatim; do not infer atomic claims or URLs.

    Reject oversized output instead of silently dropping unreviewed claims.
    The local model must check every condition within a fragment together.
    """
    if any(type(text) is not str for text in blocks):
        raise WebError("WEB_SEARCH_INVALID")
    if sum(len(text.encode("utf-8")) for text in blocks) > MAX_CLUES_BYTES:
        raise WebError("WEB_SEARCH_INVALID")
    return validate_clues(
        [
            fragment.strip()
            for text in blocks
            for fragment in re.split(r"[\r\n]+|(?<=[。！？])|(?<=[.!?])\s+", text)
            if fragment.strip()
        ]
    )
