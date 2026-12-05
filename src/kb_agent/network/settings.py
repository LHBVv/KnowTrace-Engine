"""Explicit nonsecret policy storage, outside ordinary settings and library backups."""

import json
from dataclasses import asdict

from kb_agent.network.control import WebError
from kb_agent.network.files import FILE_LOCK, checked, read_json, write
from kb_agent.network.policy import NetworkPolicy


class NetworkSettings:
    def __init__(self, directory):
        self.path = checked(checked(directory) / "settings.json")

    def read(self):
        try:
            with FILE_LOCK:
                if not checked(self.path).exists():
                    return NetworkPolicy()
                value = read_json(self.path, 8192)
            if (
                type(value) is not dict
                or set(value) != {"version", "policy"}
                or type(value["version"]) is not int
                or value["version"] not in {1, 2}
                or type(value["policy"]) is not dict
            ):
                raise ValueError
            expected = set(asdict(NetworkPolicy()))
            if value["version"] == 1:
                expected.remove("include_subdomains")
            if set(value["policy"]) != expected:
                raise ValueError
            # Old settings are exact-host approvals. Reading cannot broaden them.
            return NetworkPolicy(**value["policy"])
        except Exception:
            raise WebError("WEB_SETTINGS_INVALID") from None

    def save(self, policy):
        if type(policy) is not NetworkPolicy:
            raise WebError("WEB_POLICY_INVALID")
        raw = json.dumps(
            dict(version=2, policy=asdict(policy)), ensure_ascii=False, allow_nan=False
        ).encode("utf-8")
        if len(raw) > 8192:
            raise WebError("WEB_SETTINGS_TOO_LARGE")
        with FILE_LOCK:
            write(self.path, raw)
