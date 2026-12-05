"""Frozen self-authored Agent materials shared by execution and offline reports."""

import hashlib
import json
import re
from copy import deepcopy

PADDING = "检查外壳、指示灯及附件的完整性，记录外观情况。外观检查不能代替断电复位操作。\n" * 60


def expand_materials(value):
    data = deepcopy(value)
    if (
        type(data) is not dict
        or set(data) != {"version", "synthetic", "documents", "cases"}
        or type(data["version"]) is not int
        or data["version"] != 1
        or data["synthetic"] is not True
    ):
        raise ValueError("FIXTURE_INVALID")
    docs, cases = data["documents"], data["cases"]
    if any(type(rows) is not list or not 1 <= len(rows) <= 20 for rows in (docs, cases)):
        raise ValueError("FIXTURE_INVALID")
    identities = set()
    for row in docs:
        if (
            type(row) is not dict
            or set(row) != {"id", "title", "text"}
            or type(row["id"]) is not str
            or not re.fullmatch(r"[a-z0-9-]{1,64}", row["id"])
            or row["id"] in identities
            or any(type(row[k]) is not str or not row[k].strip() for k in ("title", "text"))
        ):
            raise ValueError("FIXTURE_INVALID")
        identities.add(row["id"])
        row["text"] = row["text"].replace("{padding}", PADDING)
    case_ids = set()
    for row in cases:
        if (
            type(row) is not dict
            or set(row) != {"id", "kind", "question", "expected_status", "checks"}
            or type(row["id"]) is not str
            or not re.fullmatch(r"[a-z0-9-]{1,64}", row["id"])
            or row["id"] in case_ids
            or type(row["kind"]) is not str
            or not row["kind"]
            or type(row["question"]) is not str
            or not 1 <= len(row["question"].strip()) <= 1000
            or row["expected_status"] not in {"supported", "insufficient"}
            or type(row["checks"]) is not list
            or not row["checks"]
        ):
            raise ValueError("FIXTURE_INVALID")
        for check in row["checks"]:
            if (
                type(check) is not dict
                or set(check) != {"text", "sources"}
                or type(check["text"]) is not str
                or not check["text"].strip()
                or type(check["sources"]) is not list
                or any(type(s) is not str or s not in identities for s in check["sources"])
                or len(check["sources"]) != len(set(check["sources"]))
            ):
                raise ValueError("FIXTURE_INVALID")
        case_ids.add(row["id"])
    expanded = json.dumps(docs, ensure_ascii=False, sort_keys=True).encode()
    return data, hashlib.sha256(expanded).hexdigest()
