"""Literal model-template boundaries inside lower-trust JSON message data.

These pure helpers retain every value and do not confer trust or change roles.
Escaping happens inside message content, before the server applies its chat
template; escaping the outer HTTP envelope alone would not protect that boundary.
This structural layer does not resolve arbitrary natural-language injection.
"""

import json
import math


def dumps_data(value, *, separators=None):
    """Encode losslessly without literal chat-template delimiters in JSON data."""
    return (
        json.dumps(value, ensure_ascii=False, allow_nan=False, separators=separators)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("[INST]", "\\u005bINST]")
        .replace("[/INST]", "\\u005b/INST]")
    )


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _constant(_):
    raise ValueError("Non-finite JSON number")


def _same_json(actual, expected):
    """Compare JSON values without Python's bool/int or tuple/list coercions."""
    if type(actual) is not type(expected):
        return False
    if type(expected) is dict:
        return (
            all(type(key) is str for key in expected)
            and actual.keys() == expected.keys()
            and all(_same_json(actual[key], value) for key, value in expected.items())
        )
    if type(expected) is list:
        return len(actual) == len(expected) and all(
            _same_json(left, right) for left, right in zip(actual, expected, strict=True)
        )
    if type(expected) is float:
        return math.isfinite(actual) and math.isfinite(expected) and actual == expected
    return type(expected) in (str, int, bool, type(None)) and actual == expected


def equivalent_payload(actual, expected):
    """Accept only canonical legacy/protected user JSON in historical rebuilds.

    Exactly one user message may have either encoding. Every other field, role,
    prompt, schema and value must match. This is not for live evidence seals,
    which continue to bind the exact submitted request.
    """
    try:
        if type(actual) is not dict or type(expected) is not dict:
            return False
        messages = expected["messages"]
        if type(messages) is not list or any(type(row) is not dict for row in messages):
            return False
        users = [i for i, row in enumerate(messages) if row.get("role") == "user"]
        if len(users) != 1:
            return False
        index = users[0]
        expected_content = messages[index]["content"]
        actual_content = actual["messages"][index]["content"]
        if type(expected_content) is not str or type(actual_content) is not str:
            return False
        data = json.loads(expected_content, object_pairs_hook=_unique, parse_constant=_constant)
        if type(data) is not dict:
            return False
        encodings = {json.dumps(data, ensure_ascii=False, allow_nan=False), dumps_data(data)}
        if expected_content not in encodings or actual_content not in encodings:
            return False
        candidate = dict(expected, messages=[dict(row) for row in messages])
        candidate["messages"][index]["content"] = actual_content
        return _same_json(actual, candidate)
    except (KeyError, IndexError, TypeError, ValueError, UnicodeError, RecursionError):
        return False
