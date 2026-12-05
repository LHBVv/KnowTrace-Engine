"""Opt-in synthetic evaluation observers; production return contracts stay unchanged."""

import json
import os
import time
from copy import deepcopy

from kb_agent.agents.planner import LocalPlanner
from kb_agent.evaluation.common import digest


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    # A scanner or reader can hold the target for a moment on Windows; a long run
    # rewrites these files thousands of times. Keep atomic replacement and retry
    # only those sharing violations, briefly; anything else still fails the record.
    for attempt in range(20):
        try:
            temporary.replace(path)
            return
        except PermissionError as exc:
            if (
                os.name != "nt"
                or getattr(exc, "winerror", None) not in {5, 32, 33}
                or attempt == 19
            ):
                raise
            time.sleep(0.025)


def usage(response):
    raw = response.get("usage") if type(response) is dict else None
    if type(raw) is not dict:
        return dict(status="unknown", input_tokens=None, output_tokens=None)
    values = [raw.get(key) for key in ("prompt_tokens", "completion_tokens")]
    if not all(type(v) is int and 0 <= v <= 2**53 - 1 for v in values):
        return dict(status="invalid", input_tokens=None, output_tokens=None)
    result = dict(status="reported", input_tokens=values[0], output_tokens=values[1])
    # Reasoning models (OpenAI) report their hidden tokens apart; they are already inside
    # completion_tokens, so the output count and every cost stay as they are.
    details = raw.get("completion_tokens_details")
    reasoning = details.get("reasoning_tokens") if type(details) is dict else None
    if type(reasoning) is int and 0 <= reasoning <= values[1]:
        result["reasoning_tokens"] = reasoning
    return result


def _phase(payload):
    """The schema name; a native planner call (#40) has tools instead, finish alone at the end."""
    if "tools" in payload and "response_format" not in payload:
        names = {tool["function"]["name"] for tool in payload["tools"]}
        return "readonly_agent_finish" if names == {"finish"} else "readonly_agent_action"
    return payload.get("response_format", {}).get("json_schema", {}).get("name", "unknown")


class RecordedGateway:
    def __init__(self, gateway, path, *, planning_directory=None):
        self.gateway, self.path = gateway, path
        self.calls, self.key, self.write_failed = [], "warmup", False
        self.planning_directory = planning_directory
        self.planning_ordinals = {}
        if planning_directory is not None:
            # Only the frozen synthetic driver opts in, in a fresh private run.
            planning_directory.mkdir(exist_ok=False)

    def planning_input(self, payload, row):
        encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        if len(encoded.encode("utf-8")) > 256 * 1024:
            raise ValueError("EVALUATION_RECORD_FAILED")
        frozen = json.loads(encoded)
        key = row["key"]
        ordinal = self.planning_ordinals.get(key, 0) + 1
        self.planning_ordinals[key] = ordinal
        index = len(self.calls)
        record = dict(
            protocol="quality-planning-input-v1",
            key=key,
            call_index=index,
            planning_ordinal=ordinal,
            phase=row["phase"],
            payload_sha256=digest(frozen),
            payload=frozen,
        )
        path = self.planning_directory / f"{index:06d}.json"
        if path.exists():
            raise ValueError("EVALUATION_RECORD_FAILED")
        write_json(path, record)
        row["planning_input"] = dict(
            protocol=record["protocol"],
            path="planning-inputs/" + path.name,
            call_index=index,
            planning_ordinal=ordinal,
            payload_sha256=record["payload_sha256"],
            record_sha256=digest(record),
        )
        self.save()
        return frozen

    def save(self):
        if self.write_failed:
            raise ValueError("EVALUATION_RECORD_FAILED")
        try:
            write_json(self.path, dict(protocol="local-usage-v1", calls=self.calls))
        except Exception:
            self.write_failed = True
            raise

    def ready(self):
        return self.gateway.ready()

    def measure_bounded(self, *args, **kwargs):
        return self.gateway.measure_bounded(*args, **kwargs)

    def complete_bounded(self, payload, **control):
        row = dict(
            key=self.key,
            phase=_phase(payload),
            attempted=False,
            returned=False,
            usage=usage(None),
            schema_valid=None,
        )
        self.calls.append(row)
        self.save()
        if self.planning_directory is not None and row["phase"] in {
            "readonly_agent_action",
            "readonly_agent_finish",
        }:
            try:
                payload = self.planning_input(payload, row)
            except Exception:
                self.write_failed = True
                raise
        original = control.get("observer")

        def observe(in_flight):
            # Persist the attempt BEFORE transport submission; preserve cancellation ownership.
            if in_flight:
                row["attempted"] = True
                self.save()
            if original is not None:
                original(in_flight)

        started = time.monotonic()
        try:
            response, metadata = self.gateway.complete_bounded(
                payload, **(control | dict(observer=observe))
            )
            row.update(returned=True, attempted=True, usage=usage(response))
            row["preflight"] = {k: metadata.get(k) for k in ("input_tokens", "output_budget")}
            return response, metadata
        finally:
            row["wall_ms"] = round((time.monotonic() - started) * 1000, 3)
            self.save()

    def rows(self, key):
        return deepcopy([row for row in self.calls if row["key"] == key])


class RecordedPlanner(LocalPlanner):
    def restore_response(self, response, observations):
        row = self.gateway.calls[-1]
        try:
            restored = super().restore_response(response, observations)
        except Exception:
            row["schema_valid"] = False
            self.gateway.save()
            raise
        row["schema_valid"] = (
            row.get("phase") != "readonly_agent_finish"
            or json.loads(restored["choices"][0]["message"]["content"])["tool"] == "finish"
        )
        self.gateway.save()
        return restored
