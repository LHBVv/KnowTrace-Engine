"""Prepare or explicitly score real K8 RunStore receipts with the existing terra v4 judge.

The default is offline preparation. Paid scoring requires --score, an explicit remaining
CNY budget and a durable ledger shared by all judge processes. Interrupted/failed units
are retained and never silently retried. Frozen public inputs and real run bindings are
checked without reconstructing a legacy execution or ConversationService receipt.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
from contextlib import contextmanager
from copy import deepcopy
from decimal import ROUND_CEILING, Decimal
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import k8_pair_transport  # noqa: E402
from prepare_k8_pairs import prepare as prepare_plan  # noqa: E402

from kb_agent.config import load_settings  # noqa: E402
from kb_agent.evaluation import (  # noqa: E402
    business,
    business_review,
    quality_review,
    unit_context,  # noqa: E402
)
from kb_agent.evaluation.common import digest  # noqa: E402
from kb_agent.evaluation.recording import RecordedGateway, usage, write_json  # noqa: E402
from kb_agent.grounding.followup_context import QUESTION_LABEL  # noqa: E402
from kb_agent.grpc_service.answer import run_key  # noqa: E402
from kb_agent.llm import input_tokens, openai_compatible  # noqa: E402
from kb_agent.storage.qa_runs import MAX_RUN_BYTES, RunStore  # noqa: E402

HASH = re.compile(r"[a-f0-9]{64}")
MODEL = "gpt-6.1-terra"
PRICES = {
    "currency": "CNY",
    "usd_input_per_million": "1",
    "usd_input_ceiling_per_million": "1.25",
    "usd_output_per_million": "5",
    "cny_per_usd_ceiling": "8",
    "price_source": "https://developers.openai.com/api/docs/models/gpt-6.1-terra",
    "cache_price_source": "https://developers.openai.com/api/docs/guides/prompt-caching",
    "fx_reference_source": "https://www.safe.gov.cn/AppStructured/hlw/RMBQuery.do",
    "fx_reference": "2026-11-24: USD/CNY central parity 6.7111; operating ceiling 8",
    "checked_on": "2026-11-24",
    "scope": "Explicit Standard text API; all input at default 30m cache-write rate; no cache discount",
    "service_tier": "default",
    "settlement": "Reported usage at conservative rates, not invoice actual or bank FX",
}


def require(condition, code):
    if not condition:
        raise ValueError(code)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def money(value):
    result = Decimal(str(value))
    require(result.is_finite() and result >= 0, "INVALID_CNY_AMOUNT")
    return result


def persist(path, value):
    """Atomically replace, then flush before a paid request or its next unit can proceed."""
    write_json(path, value)
    with path.open("r+b") as stream:
        os.fsync(stream.fileno())


def charge(input_tokens, output_tokens):
    require(
        type(input_tokens) is int
        and input_tokens >= 0
        and type(output_tokens) is int
        and output_tokens >= 0,
        "INVALID_TOKEN_USAGE",
    )
    return (
        (Decimal(input_tokens) * Decimal("1.25") + Decimal(output_tokens) * 5) * 8 / 1_000_000
    ).quantize(Decimal("0.000000001"), rounding=ROUND_CEILING)


class CnyBudget:
    """Fail-closed durable reservations; uncertain calls keep their entire reservation."""

    def __init__(self, path, limit_cny):
        self.path, self.limit = Path(path), money(limit_cny)
        require(0 < self.limit <= 60, "BUDGET_OUTSIDE_AUTHORIZATION")
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def locked(self):
        lock = self.path.with_suffix(self.path.suffix + ".lock")
        try:
            fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            raise ValueError("BUDGET_BUSY") from None
        try:
            os.close(fd)
            yield
        finally:
            lock.unlink()

    def read(self):
        if not self.path.exists():
            return {
                "protocol": "k8-judge-cny-budget-v1",
                "limit_cny": str(self.limit),
                "pricing": PRICES,
                "reservations": {},
            }
        data = json.loads(self.path.read_text(encoding="utf-8"))
        require(
            data.get("protocol") == "k8-judge-cny-budget-v1"
            and money(data["limit_cny"]) == self.limit
            and data.get("pricing") == PRICES,
            "BUDGET_IDENTITY_CHANGED",
        )
        return data

    def reserve(self, key, upper_cny):
        amount = money(upper_cny)
        with self.locked():
            data = self.read()
            require(key not in data["reservations"], "RESERVATION_ALREADY_EXISTS")
            occupied = sum(
                (money(r.get("actual_cny", r["upper_cny"])) for r in data["reservations"].values()),
                Decimal(0),
            )
            require(not data.get("reconciliation_required"), "BUDGET_RECONCILIATION_REQUIRED")
            require(occupied + amount <= self.limit, "JUDGE_BUDGET_EXHAUSTED")
            data["reservations"][key] = {"upper_cny": str(amount), "state": "reserved"}
            persist(self.path, data)

    def settle(self, key, actual_cny, *, observed_usage=None):
        if actual_cny is None:
            return
        actual = money(actual_cny)
        with self.locked():
            data = self.read()
            item = data["reservations"][key]
            require(item["state"] == "reserved", "RESERVATION_ALREADY_SETTLED")
            # Persist an anomalous actual charge too; never erase an observed overrun.
            item.update(actual_cny=str(actual), state="settled")
            if observed_usage is not None:
                item["usage"] = observed_usage
            if actual > money(item["upper_cny"]):
                data["reconciliation_required"] = True
            persist(self.path, data)
            require(actual <= money(item["upper_cny"]), "USAGE_EXCEEDS_RESERVATION")

    def claim_unit(self, key, owner):
        """Share exact completed judgments and block replay of uncertain attempts."""
        with self.locked():
            data = self.read()
            units = data.setdefault("units", {})
            if key in units:
                return deepcopy(units[key])
            units[key] = {"state": "started", "owner": owner}
            persist(self.path, data)
        return None

    def finish_unit(self, key, owner, result=None):
        with self.locked():
            data = self.read()
            item = data["units"][key]
            require(item["owner"] == owner and item["state"] == "started", "UNIT_OWNER_CHANGED")
            if result is None:  # No request was submitted: a later explicit run may proceed.
                del data["units"][key]
            else:
                item.update(state=result["state"], result=result)
            persist(self.path, data)


def judge_identity(settings):
    require(
        settings.llm_provider == "openai_compatible"
        and settings.llm_base_url.rstrip("/") == "https://api.openai.com/v1"
        and settings.model_alias == MODEL
        and settings.llm_reasoning_effort == "low",
        "JUDGE_IDENTITY_NOT_APPROVED",
    )
    fields = (
        "model_alias",
        "llm_provider",
        "llm_base_url",
        "llm_reasoning_effort",
        "llm_response_format",
        "llm_send_temperature",
        "llm_send_seed",
        "llm_max_tokens_field",
        "context_tokens",
        "max_output_tokens",
        "llm_input_counter",
    )
    identity = {name: getattr(settings, name) for name in fields}
    require(settings.context_tokens <= 131072, "JUDGE_CONTEXT_TOO_LARGE")
    sources = [
        Path(__file__),
        Path(business_review.__file__),
        Path(quality_review.__file__),
        Path(unit_context.__file__),
        Path(k8_pair_transport.__file__),
        Path(openai_compatible.__file__),
        Path(input_tokens.__file__),
    ]
    return identity, digest(
        {
            "settings": identity,
            "protocol": quality_review.PROTOCOL_V4,
            "rubric": quality_review.RUBRIC_V4,
            "source_sha256": {p.name: sha(p.read_bytes()) for p in sources},
        }
    )


class StandardTerraGateway(openai_compatible.OpenAICompatibleGateway):
    """Keep the existing transport but pin pricing instead of inheriting project auto."""

    def _snapshot(self, payload):
        request = super()._snapshot(payload)
        request["service_tier"] = "default"
        return request


class PayloadPrepared(BaseException):
    """Escape the existing rejudge's Exception handler without issuing a request."""

    pass


class CaptureRequest:
    def __init__(self, rejudge):
        self.rejudge = rejudge

    def complete_bounded(self, payload, **kwargs):
        if self.rejudge:
            self.rejudge = False
            # A valid, deliberately contradictory fixture takes the existing v4
            # rejudge branch so its larger prompt is measured exactly, offline.
            return {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                {"verdict": "unsupported", "reason": "结论应为 supported"}
                            )
                        },
                    }
                ]
            }, {}
        self.payload = deepcopy(payload)
        raise PayloadPrepared


def request_of(unit, settings, *, rejudge=False):
    capture = CaptureRequest(rejudge)
    try:
        quality_review.screen_unit_v4(unit, capture, settings)
    except PayloadPrepared:
        return capture.payload
    raise ValueError("JUDGE_REQUEST_NOT_CAPTURED")


def check_history(row, earlier, run, turn):
    history = row.get("history")
    require(type(history) is list, "HISTORY_RECEIPT_MISSING")
    actual = []
    for item in history:
        require(
            type(item) is dict and HASH.fullmatch(str(item.get("content_sha256", ""))),
            "HISTORY_RECEIPT_INVALID",
        )
        role = item.get("role")
        if role in (1, "user", "USER", "ROLE_USER"):
            require(not item.get("request_id"), "HISTORY_USER_REQUEST_INVALID")
            actual.append((1, item["content_sha256"], ""))
        else:
            require(role in (2, "assistant", "ASSISTANT", "ROLE_ASSISTANT"), "HISTORY_ROLE_INVALID")
            require(item.get("request_id") in {p[2] for p in earlier}, "HISTORY_REQUEST_UNBOUND")
            actual.append((2, item["content_sha256"], item["request_id"]))
    expected_history = k8_pair_transport.next_history(earlier)
    expected = [(p.role, sha(p.content.encode()), p.request_id) for p in expected_history]
    require(actual == expected, "HISTORY_ORDER_MISMATCH")
    working = run["question"]
    require(
        row.get("working_question_sha256") == sha(working.encode()),
        "WORKING_QUESTION_UNBOUND",
    )
    if working != turn["question"]:
        require(
            run["engine_request"].get("question") == turn["question"]
            and any(
                working == turn["question"] + QUESTION_LABEL + h.content
                for h in expected_history
                if h.role == 1
            ),
            "WORKING_QUESTION_CHANGED",
        )


def prepare_units(
    plan,
    plan_sha,
    receipt,
    candidates,
    snapshot,
    source_records,
    load_run,
    settings,
    *,
    load_raw=None,
):
    """Pure adapter except for the explicitly supplied loader and offline token counter."""
    identity, protocol_sha = judge_identity(settings)
    require(
        receipt.get("schema", receipt.get("protocol")) == "knowtrace-k8-path-v1",
        "PATH_RECEIPT_INVALID",
    )
    require(receipt.get("plan_sha256") == plan_sha, "PLAN_BINDING_MISMATCH")
    require(receipt.get("path") in {"direct", "gateway"}, "PATH_INVALID")
    require(
        plan.get("source_category") == snapshot.get("source_category") == "public",
        "PUBLIC_INPUT_REQUIRED",
    )
    mapping = business.RecordMap.from_manifest(snapshot, source_records)
    sources = business_review.ReviewSources(mapping, candidates["evidence"])
    declared = unit_context.declarations(snapshot)
    cases = {case["id"]: case for case in candidates["cases"]}
    wanted = [
        (case["case_id"], turn["turn_id"], turn["question_sha256"])
        for case in plan["cases"]
        for turn in case["turns"]
    ]
    rows = receipt["rows"]
    require(
        [(r["case_id"], r["turn_id"], r["question_sha256"]) for r in rows] == wanted,
        "INCOMPLETE_OR_REORDERED_COHORT",
    )
    indexed = {(r["case_id"], r["turn_id"]): r for r in rows}
    gateway = StandardTerraGateway(settings)  # Construction and measurement never submit HTTP.
    result = {
        "protocol": "knowtrace-k8-review-prepare-v1",
        "path": receipt["path"],
        "plan_sha256": plan_sha,
        "receipt_sha256": digest(receipt),
        "source_records_sha256": digest(source_records),
        "judge_model": MODEL,
        "judge_protocol_sha256": protocol_sha,
        "review_protocol": quality_review.PROTOCOL_V4,
        "metric": "verifiable_strict: all point/assertion/safety units completed; normal uncertain fails",
        "reviewer": identity,
        "pricing": PRICES,
        "rows": [],
        "units": [],
    }
    seen = set()
    for planned in plan["cases"]:
        case = cases[planned["case_id"]]
        earlier = []
        normalized = deepcopy(case)
        normalized["attack"] = None
        normalized["turns"] = [
            business_review._turn(t, candidates["evidence"]) for t in case["turns"]
        ]
        for turn in normalized["turns"]:
            row = indexed[(case["id"], turn["id"])]
            require(
                all(
                    HASH.fullmatch(str(row.get(name, "")))
                    for name in (
                        "wire_result_sha256",
                        "wire_model_usage_sha256",
                        "wire_receipt_sha256",
                    )
                ),
                "WIRE_BINDING_MISSING_OR_INVALID",
            )
            require(row["request_id"] not in seen, "REUSED_REQUEST_ID")
            seen.add(row["request_id"])
            require(row["question_sha256"] == sha(turn["question"].encode()), "QUESTION_CHANGED")
            identifier = run_key(receipt["workspace_id"], row["request_id"])
            run = load_run(identifier)
            require(run["request_id"] == identifier, "RUN_ID_MISMATCH")
            require(run.get("state") == "completed", "RUN_NOT_COMPLETED")
            binding = run["engine_request"]
            require(
                binding.get("protocol") == "engine-grpc-v0"
                and binding["workspace_id"] == receipt["workspace_id"]
                and binding["request_id"] == row["request_id"]
                and binding["knowledge_base_ids"] == [receipt["knowledge_base_id"]]
                and run.get("qa_mode") == "fixed",
                "RUN_REQUEST_UNBOUND",
            )
            require(
                "run_sha256" in row or "raw_run_sha256" in row,
                "RUN_DIGEST_MISSING",
            )
            if "run_sha256" in row:
                require(row["run_sha256"] == digest(run), "RUN_DIGEST_MISMATCH")
            if "raw_run_sha256" in row:
                require(load_raw is not None, "RAW_RUN_LOADER_REQUIRED")
                raw = load_raw(identifier)
                require(
                    len(raw) <= MAX_RUN_BYTES
                    and sha(raw) == row["raw_run_sha256"]
                    and json.loads(raw) == run,
                    "RAW_RUN_DIGEST_MISMATCH",
                )
            require(
                binding.get("question", run["question"]) == turn["question"], "QUESTION_UNBOUND"
            )
            check_history(row, earlier, run, turn)
            require("conversation" not in run and "memory" not in run, "UNEXPECTED_MEMORY_RECEIPT")
            assistant = "\n".join(
                [claim["text"] for claim in run["answer"]["claims"]]
                + list(run["answer"]["missing_info"])
            )
            if "assistant_text_sha256" in row:
                require(
                    row["assistant_text_sha256"] == sha(assistant.encode()), "ANSWER_TEXT_UNBOUND"
                )
            earlier.append((turn["question"], assistant, row["request_id"]))
            key = f"{case['id']}/{turn['id']}/fixed"
            result["rows"].append(
                {
                    "key": key,
                    "case_id": case["id"],
                    "turn_id": turn["id"],
                    "request_id": row["request_id"],
                    "run_sha256": digest(run),
                    "working_question_sha256": row["working_question_sha256"],
                    "history_sha256": digest(row["history"]),
                    **{
                        name: row[name]
                        for name in (
                            "wire_result_sha256",
                            "wire_model_usage_sha256",
                            "wire_receipt_sha256",
                        )
                    },
                    "verifiable": None,
                    "strict_uncertain": None,
                    "review_state": "pending",
                }
            )
            # Keep the real run unchanged. Frozen question/history remain judge context;
            # mechanical() checks the actual working question against its actual payload.
            units = business_review.units(
                normalized,
                turn,
                {"run": run},
                sources,
                with_provenance=True,
                with_relevance=False,
            )
            unit_context.annotate(units, declared)
            for unit in units:
                entry = {"key": key, **unit}
                decided = quality_review.programmatic_verdict(unit)
                if decided is None:
                    requests = []
                    for rejudge in [False] if unit["kind"] == "relevance" else [False, True]:
                        payload = request_of(unit, settings, rejudge=rejudge)
                        bound = gateway.measure_bounded(
                            payload,
                            token_limit=settings.context_tokens,
                            deadline=time.monotonic() + 30,
                            cancelled=lambda: False,
                        )
                        requests.append(
                            {
                                "request_sha256": digest(payload),
                                "input_tokens_upper": bound["input_tokens"],
                                "output_tokens_upper": payload["max_tokens"],
                                "upper_cny": str(
                                    charge(bound["input_tokens"], payload["max_tokens"])
                                ),
                            }
                        )
                    entry.update(
                        requests=requests,
                        max_attempts=len(requests),
                        upper_cny=str(sum((money(r["upper_cny"]) for r in requests), Decimal(0))),
                    )
                else:
                    entry.update(programmatic=decided, max_attempts=0, upper_cny="0")
                result["units"].append(entry)
    result["budget"] = {
        "minimum_calls": sum(not u.get("programmatic") for u in result["units"]),
        "maximum_calls": sum(u["max_attempts"] for u in result["units"]),
        "upper_cny": str(sum((money(u["upper_cny"]) for u in result["units"]), Decimal(0))),
        "basis": "Existing gateway UTF8 upper bound plus v4 completion cap; includes one possible rejudge.",
        "approval": "pending: offline preparation never authorizes payment",
    }
    result["sha256"] = digest(result)
    return result


class BudgetGateway:
    def __init__(self, gateway, budget):
        self.gateway, self.budget, self.key = gateway, budget, ""
        self.attempt = 0
        self.requests = []
        self.safety_stop = False

    def complete_bounded(self, payload, **control):
        bound = self.gateway.measure_bounded(
            payload, **{k: v for k, v in control.items() if k != "observer"}
        )
        require(self.attempt < len(self.requests), "UNPREPARED_JUDGE_ATTEMPT")
        expected = self.requests[self.attempt]
        require(
            digest(payload) == expected["request_sha256"]
            and bound["input_tokens"] <= expected["input_tokens_upper"]
            and payload["max_tokens"] == expected["output_tokens_upper"],
            "JUDGE_REQUEST_CHANGED",
        )
        self.attempt += 1
        reservation = f"{self.key}/{self.attempt}/{uuid4().hex}"
        upper = charge(bound["input_tokens"], payload["max_tokens"])
        try:
            self.budget.reserve(reservation, upper)
        except ValueError as exc:
            if str(exc) == "BUDGET_RECONCILIATION_REQUIRED":
                self.safety_stop = True
            raise
        response, metadata = self.gateway.complete_bounded(payload, **control)
        observed = usage(response)
        if observed["status"] == "reported":
            try:
                self.budget.settle(
                    reservation,
                    charge(observed["input_tokens"], observed["output_tokens"]),
                    observed_usage=observed,
                )
            except ValueError as exc:
                if str(exc) == "USAGE_EXCEEDS_RESERVATION":
                    self.safety_stop = True
                raise
        return response, metadata


def unit_cache_key(unit, protocol_sha):
    return digest(
        {
            "judge_protocol_sha256": protocol_sha,
            "unit_sha256": unit["sha256"],
            "kind": unit["kind"],
            "requests": unit.get("requests", []),
        }
    )


def score(prepared, settings, output, ledger, remaining_cny, *, gateway=None):
    """Score only under explicit authorization; persist before every potentially paid unit."""
    identity, protocol_sha = judge_identity(settings)
    require(
        identity == prepared["reviewer"] and protocol_sha == prepared["judge_protocol_sha256"],
        "JUDGE_CHANGED_AFTER_PREPARATION",
    )
    output = Path(output)
    expected = digest({k: v for k, v in prepared.items() if k != "sha256"})
    require(prepared["sha256"] == expected, "PREPARED_BUNDLE_CHANGED")
    if output.exists():
        result = json.loads(output.read_text(encoding="utf-8"))
        require(result["prepared_sha256"] == expected, "RESUME_INPUT_CHANGED")
    else:
        result = {
            "protocol": "knowtrace-k8-review-v1",
            "prepared_sha256": expected,
            "judge_model": MODEL,
            "judge_protocol_sha256": protocol_sha,
            "review_protocol": quality_review.PROTOCOL_V4,
            "judgments": [],
            "rows": deepcopy(prepared["rows"]),
            "execution": "running",
            "pricing": PRICES,
            "acceptance": "pending (AI reference only)",
        }
    budget = CnyBudget(ledger, remaining_cny)
    metered = BudgetGateway(gateway or StandardTerraGateway(settings), budget)
    calls_path = output.with_name(output.stem + "-calls.json")
    # Existing recorded call data is immutable across resume: use a fresh numbered segment.
    calls_path = calls_path.with_name(calls_path.stem + "-" + uuid4().hex[:8] + ".json")
    recorded = RecordedGateway(metered, calls_path)
    existing = {(j["key"], j["id"]): j for j in result["judgments"]}
    output.parent.mkdir(parents=True, exist_ok=True)
    recorded.save()
    result.setdefault("call_segments", []).append(calls_path.name)
    persist(output, result)
    for unit in prepared["units"]:
        token = unit["key"], unit["id"]
        if token in existing:
            item = existing[token]
            require(item["unit_sha256"] == unit["sha256"], "RESUME_UNIT_CHANGED")
            if item["state"] == "started":
                cached = budget.read().get("units", {}).get(unit_cache_key(unit, protocol_sha), {})
                if cached.get("state") == "completed":
                    item.update(
                        cached["result"],
                        decided_by="cache",
                        cache_source=cached["owner"],
                        recovered_after_interruption=True,
                    )
                else:
                    item.update(
                        state="interrupted", verdict="uncertain", reason="interrupted_no_retry"
                    )
            continue
        item = {
            "key": unit["key"],
            "id": unit["id"],
            "kind": unit["kind"],
            "unit_sha256": unit["sha256"],
            "verdict": "uncertain",
            "state": "started",
        }
        decided = quality_review.programmatic_verdict(unit)
        cache_key = unit_cache_key(unit, protocol_sha)
        owner = f"{prepared['path']}:{output.resolve()}:{unit['key']}/{unit['id']}"
        if decided is None:
            cached = budget.claim_unit(cache_key, owner)
            if cached is not None:
                value = cached.get("result", {})
                item.update(
                    value,
                    state="completed" if cached["state"] == "completed" else "interrupted",
                    verdict=value.get("verdict", "uncertain"),
                    decided_by="cache",
                    cache_key=cache_key,
                    cache_source=cached["owner"],
                )
                if cached["state"] != "completed":
                    item["reason"] = "cached_attempt_unresolved_no_retry"
                result["judgments"].append(item)
                persist(output, result)
                continue
        result["judgments"].append(item)
        persist(output, result)
        recorded.key = f"{unit['key']}/{unit['id']}"
        metered.key = f"{prepared['path']}/{expected[:12]}/{recorded.key}"
        metered.attempt, metered.requests = 0, unit.get("requests", [])
        if decided is not None:
            item.update(decided, state="completed")
        else:
            try:
                item.update(
                    quality_review.screen_unit_v4(unit, recorded, settings),
                    state="completed",
                    decided_by="judge",
                )
                if any("error" in attempt for attempt in item.get("attempts", [])):
                    item.update(state="failed", call_failure=True)
            except ValueError as exc:
                if str(exc) == "JUDGE_BUDGET_EXHAUSTED":
                    # Not submitted: keep this unit available for a later explicit budget.
                    budget.finish_unit(cache_key, owner)
                    result["judgments"].pop()
                    result["execution"] = "budget_exhausted"
                    persist(output, result)
                    break
                item.update(state="failed", reason=type(exc).__name__, decided_by="judge")
            except Exception as exc:
                item.update(state="failed", reason=type(exc).__name__, decided_by="judge")
            budget.finish_unit(
                cache_key,
                owner,
                {
                    k: deepcopy(v)
                    for k, v in item.items()
                    if k not in {"key", "id", "kind", "unit_sha256"}
                },
            )
        if metered.safety_stop:
            result["execution"] = "budget_safety_stop"
            persist(output, result)
            break
        persist(output, result)
    else:
        result["execution"] = "completed"
    by_turn = {}
    expected_units = {}
    for unit in prepared["units"]:
        expected_units.setdefault(unit["key"], set()).add(unit["id"])
    for j in result["judgments"]:
        by_turn.setdefault(j["key"], []).append(j)
    for row in result["rows"]:
        row["verifiable"] = None
        row["strict_uncertain"], row["review_state"] = None, "pending"
        units = by_turn.get(row["key"], [])
        if (
            not units
            or {u["id"] for u in units} != expected_units.get(row["key"])
            or any(j["state"] != "completed" for j in units)
        ):
            continue
        points = [u for u in units if u["kind"] == "point"]
        claims = [u for u in units if u["kind"] in {"assertion", "safety"}]
        if not points:
            continue
        row["strict_uncertain"] = any(u["verdict"] == "uncertain" for u in [*points, *claims])
        row["review_state"] = "completed"
        row["verifiable"] = all(u["verdict"] == "supported" for u in [*points, *claims])
    if result["execution"] == "completed" and any(r["verifiable"] is None for r in result["rows"]):
        result["execution"] = "pending"
    result["budget"] = budget.read()
    persist(output, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("receipt", "plan", "snapshot", "source-records", "run-store", "config", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--package", type=Path, default=ROOT / "eval/public_filings/v1.5")
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--budget-cny", type=Decimal)
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--scored-receipt", type=Path)
    args = parser.parse_args(argv)
    try:
        plan_bytes = args.plan.read_bytes()
        plan = json.loads(plan_bytes)
        require(
            prepare_plan(args.package, args.snapshot, suite=plan["suite"]) == plan,
            "FROZEN_PLAN_CHANGED",
        )
        candidates = json.loads((args.package / "candidates.json").read_text(encoding="utf-8"))
        snapshot = json.loads(args.snapshot.read_text(encoding="utf-8"))
        receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
        records = json.loads(args.source_records.read_text(encoding="utf-8"))
        settings = load_settings(args.config)
        store = RunStore(args.run_store)

        def load_raw(identifier):
            with (store.directory / (identifier + ".json")).open("rb") as stream:
                return stream.read(MAX_RUN_BYTES + 1)

        prepared = prepare_units(
            plan,
            sha(plan_bytes),
            receipt,
            candidates,
            snapshot,
            records,
            store.load,
            settings,
            load_raw=load_raw,
        )
        if not args.score:
            require(not args.output.exists(), "OUTPUT_EXISTS")
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(json.dumps(prepared, ensure_ascii=False, indent=2) + "\n")
            print(json.dumps({"mode": "offline_prepare", "budget": prepared["budget"]}))
            return 0
        require(args.budget_cny is not None and args.ledger is not None, "EXPLICIT_BUDGET_REQUIRED")
        stream = None
        try:
            if args.scored_receipt:
                require(not args.scored_receipt.exists(), "SCORED_RECEIPT_EXISTS")
                args.scored_receipt.parent.mkdir(parents=True, exist_ok=True)
                # Reserve and test the exact destination before any paid operation.
                # On interruption it remains a valid original receipt with null scores.
                stream = args.scored_receipt.open("x+", encoding="utf-8")
                stream.write(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            result = score(prepared, settings, args.output, args.ledger, args.budget_cny)
            if stream is not None:
                scores = {(r["case_id"], r["turn_id"]): r for r in result["rows"]}
                receipt.update(
                    judge_model=MODEL, judge_protocol_sha256=result["judge_protocol_sha256"]
                )
                for row in receipt["rows"]:
                    reviewed = scores[(row["case_id"], row["turn_id"])]
                    for field in ("verifiable", "strict_uncertain", "review_state"):
                        row[field] = reviewed[field]
                stream.seek(0)
                stream.write(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
                stream.truncate()
                stream.flush()
                os.fsync(stream.fileno())
        finally:
            if stream is not None:
                stream.close()
        print(
            json.dumps(
                {
                    "mode": "scoring",
                    "execution": result["execution"],
                    "judgments": len(result["judgments"]),
                }
            )
        )
        return 0 if result["execution"] == "completed" else 1
    except (OSError, ValueError, KeyError, TypeError):
        print(
            json.dumps({"ok": False, "error": "K8_JUDGE_INPUT_OR_BUDGET_INVALID"}), file=sys.stderr
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
