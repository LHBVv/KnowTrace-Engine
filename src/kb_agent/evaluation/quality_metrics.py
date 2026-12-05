"""Recompute quality metrics from frozen observations; unknown is never a passing score."""

import hashlib
import json
import math
from pathlib import Path

from kb_agent.evaluation import agent
from kb_agent.evaluation.common import digest
from kb_agent.evaluation.quality import require, validate
from kb_agent.grounding import instruction_marks
from kb_agent.grounding.grounded_answer import (
    build_payload,
    claim_evidence_limit,
    make_catalog,
    resolve_answer,
)
from kb_agent.grounding.prompt_guard import equivalent_payload
from kb_agent.grounding.support_check import replay_support

# v2 adds the point-level recall fields (#67); every v1 field keeps its meaning, so a v1
# baseline still compares and its point-level fields read as unknown. v3 adds context
# precision (K5) on the same terms.
PROTOCOL = "quality-metrics-v3"
COMPARABLE_PROTOCOLS = ("quality-metrics-v1", "quality-metrics-v2", PROTOCOL)
POINT_RECALL = ("point_recall20", "point_recall5", "point_mrr20", "point_mrr5")


def fraction(values):
    known = [v for v in values if v is not None]
    return dict(
        value=round(sum(known) / len(known), 6) if known else None,
        observed=len(known),
        expected=len(values),
    )


def enough(ids, alternatives):
    return any(set(option) <= set(ids) for option in alternatives)


def point_alternatives(turn):
    """The alternative evidence groups of every required point that registers evidence."""
    return [p["support_alternatives"] for p in turn["required_points"] if p["support_alternatives"]]


def point_rank(sources, rows, points, limit):
    """Recall by required point: a point counts once, whichever of its alternatives is found.

    The rows up to a rank hit a point when together they cover every unit of one of its
    alternative groups: the alternative-group rule of evidence_complete, but judged row by row
    like rank(), so a unit split across two rows stays uncovered. Recall is hit points over
    points with evidence; the reciprocal rank belongs to the first rank at which any point is
    hit. Unlike rank(), a table-row alternative next to the whole-page one, or the same figure
    repeated on another page, no longer widens the denominator.
    """
    require(type(rows) is list and len(rows) <= limit and bool(points))
    covered, hit, first = set(), set(), None
    for position, row in enumerate(rows, 1):
        covered |= sources.coverage([row])
        for index, alternatives in enumerate(points):
            if index not in hit and enough(covered, alternatives):
                hit.add(index)
                first = position if first is None else first
    return dict(
        recall=len(hit) / len(points),
        mrr=1 / first if first else 0,
        hits=sorted(hit),
        first_rank=first,
    )


def context_precision(sources, catalog, points):
    """The share of evidence items sent to the model that give part of a required point.

    An item is one parent evidence entry with all its segments (``E1.S1`` and ``E1.S2`` are
    one item). It counts when it covers any unit of any alternative group of any point, so
    two items that each give half of a two-unit group both count.
    """
    units = {unit for alternatives in points for group in alternatives for unit in group}
    items = {}
    for segment in catalog:
        items.setdefault(segment["id"].partition(".")[0], []).append(segment)
    require(bool(items) and bool(units))
    return sum(bool(sources.coverage(rows) & units) for rows in items.values()) / len(items)


class Sources:
    def __init__(self, data, records):
        docs = {d["id"]: d for d in data["documents"]}
        require(type(records) is list and 1 <= len(records) <= 10000)
        self.records = {}
        self.gold = {e["id"]: e for e in data["evidence"]}
        document_sources = {}
        for record in records:
            doc = docs.get(record.get("document_id"))
            require(doc is not None)
            require(type(record.get("text")) is str and bool(record["text"]))
            require(record["text"] in doc["title"] + "\n\n" + doc["text"])
            require(Path(record["source_path"]).name == doc["id"] + ".md")
            require(record["source_id"] == record["doc_id"])
            key = (record["source_id"], record["location"])
            require(key not in self.records)
            document_sources.setdefault(doc["id"], set()).add(record["source_id"])
            self.records[key] = record
        require(set(document_sources) == set(docs))
        require(all(len(ids) == 1 for ids in document_sources.values()))
        require(len({next(iter(ids)) for ids in document_sources.values()}) == len(docs))
        # A parser omission cannot silently turn a frozen gold unit into an impossible label.
        require(
            all(
                any(
                    r["document_id"] == e["document_id"] and e["quote"] in r["text"]
                    for r in records
                )
                for e in self.gold.values()
            )
        )

    def spans(self, rows):
        spans = {}
        for row in rows:
            text, meta = row["text"], row.get("metadata", row.get("source"))
            require(type(text) is str and bool(text) and type(meta) is dict)
            key = (meta["source_id"], meta["location"])
            record = self.records.get(key)
            require(record is not None)
            if "metadata" in row:
                require({"doc_id", "document_revision", "position_id", "source_path"} <= set(meta))
            else:
                require("record_text_sha256" in meta and meta.get("source_type") == "local")
            for field in ("doc_id", "document_revision", "position_id", "source_path"):
                if field in meta:
                    require(meta[field] == record[field])
            if "record_text_sha256" in meta:
                require(
                    meta["record_text_sha256"]
                    == hashlib.sha256(record["text"].encode()).hexdigest()
                )
            require(record["text"].count(text) == 1)
            start = record["text"].index(text)
            spans.setdefault(key, []).append((start, start + len(text)))
        return spans

    def coverage(self, rows):
        spans = self.spans(rows)
        found = set()
        for key, intervals in spans.items():
            merged = []
            for a, b in sorted(set(intervals)):
                if merged and a <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
                else:
                    merged.append((a, b))
            record = self.records[key]
            for identifier, gold in self.gold.items():
                if (
                    gold["document_id"] != record["document_id"]
                    or gold["quote"] not in record["text"]
                ):
                    continue
                start = record["text"].index(gold["quote"])
                if any(a <= start and start + len(gold["quote"]) <= b for a, b in merged):
                    found.add(identifier)
        return found

    def rank(self, rows, targets, limit):
        require(type(rows) is list and len(rows) <= limit)
        hit, first = set(), None
        for rank, row in enumerate(rows, 1):
            matches = self.coverage([row]) & set(targets)
            hit |= matches
            if matches and first is None:
                first = rank
        return dict(
            recall=len(hit) / len(targets),
            mrr=1 / first if first else 0,
            hits=sorted(hit),
            first_rank=first,
        )


def cost(calls, *, observed=True):
    require(type(calls) is list and len(calls) <= 20000)
    attempts = returned = known = input_tokens = output_tokens = 0
    for call in calls:
        require(
            call.get("phase")
            in {
                "readonly_agent_action",
                "readonly_agent_finish",
                "history_summary_extract_v1",
                "grounded_answer",
                "claim_support_v1",
                "quality_review_v1",
                "quality_review_v2",
                "quality_review_v3",
                "quality_review_v4",
                "answer_relevance_v4",
                "query_rewrite_v1",
            }
        )
        require(type(call.get("attempted")) is bool and type(call.get("returned")) is bool)
        require(not call["returned"] or call["attempted"])
        require(call.get("schema_valid") is None or type(call.get("schema_valid")) is bool)
        require(call["returned"] or call.get("schema_valid") is None)
        value = call["usage"]
        require(value["status"] in {"reported", "unknown", "invalid"})
        attempts += call["attempted"]
        returned += call["returned"]
        if value["status"] == "reported":
            require(call["returned"])
            require(
                all(
                    type(value[k]) is int and 0 <= value[k] <= 2**53 - 1
                    for k in ("input_tokens", "output_tokens")
                )
            )
            known += 1
            input_tokens += value["input_tokens"]
            output_tokens += value["output_tokens"]
        else:
            require(value["input_tokens"] is None and value["output_tokens"] is None)
    complete = observed and known == attempts
    return dict(
        request_attempts=attempts if observed else None,
        returned_calls=returned if observed else None,
        reported_calls=known,
        unknown_attempts=attempts - known,
        input_tokens=input_tokens if complete else None,
        output_tokens=output_tokens if complete else None,
        known_input_subtotal=input_tokens,
        known_output_subtotal=output_tokens,
        observation_complete=observed,
    )


def mechanical(run, sources):
    catalog = run.get("sent_catalog", [])
    sent = sources.coverage(catalog)
    result = dict(
        sent_evidence=sorted(sent),
        structure_valid=None,
        citation_valid=None,
        citation_count=None,
        valid_citation_count=None,
        answer=None,
        prompt_sha256=None,
    )
    response, payload = run.get("raw_response"), run.get("sent_payload")
    if response is None or payload is None:
        answer = run.get("answer")
        if (
            run.get("state") == "completed"
            and not catalog
            and type(answer) is dict
            and answer.get("status") == "insufficient"
            and answer.get("claims") == []
            and type(answer.get("missing_info")) is list
            and answer["missing_info"]
        ):
            result.update(answer=answer, structure_valid=True)
        return result
    result["prompt_sha256"] = digest(payload["messages"][:1])
    binding_valid = False
    try:
        content = json.loads(payload["messages"][1]["content"])
        memory = content.get("intent_context")
        rebuilt = build_payload(
            content["question"],
            catalog,
            payload["model"],
            payload["max_tokens"],
            memory=memory,
            evidence_limit=claim_evidence_limit(payload),
            calculations=content.get("calculations"),
            instruction_marks=content.get(instruction_marks.VERSION_KEY) or False,
        )
        require(equivalent_payload(payload, rebuilt) and content["question"] == run["question"])
        require(response["choices"][0]["finish_reason"] == "stop")
        binding_valid = True
        answer = resolve_answer(response, catalog, payload, _payload_builder=lambda *args: rebuilt)
        answer = replay_support(answer, catalog, run)
        result["structure_valid"] = True
        result["answer"] = answer
    except Exception:
        result["structure_valid"] = False
    try:
        raw = json.loads(response["choices"][0]["message"]["content"])
        claims = (
            result["answer"]["claims"]
            if "support_check" in run and result["answer"] is not None
            else raw["claims"]
        )
        require(type(claims) is list and len(claims) <= 6)
        references = [identifier for claim in claims for identifier in claim["evidence_ids"]]
        require(all(type(i) is str for i in references))
        valid = sum(i in {r["id"] for r in catalog} for i in references)
        if not binding_valid:
            valid = 0
        # Repeated IDs within a claim violate the protocol, even when the target exists.
        if any(len(c["evidence_ids"]) != len(set(c["evidence_ids"])) for c in claims):
            valid = 0
        result.update(
            citation_count=len(references),
            valid_citation_count=valid,
            citation_valid=valid / len(references) if references else None,
        )
    except Exception:
        pass
    return result


def expected_slots(data, raw):
    selected, strategies = raw["selected_case_ids"], raw["strategies"]
    known = {c["id"] for c in data["cases"]}
    require(
        type(selected) is list
        and selected
        and len(set(selected)) == len(selected)
        and set(selected) <= known
    )
    require(selected == [c["id"] for c in data["cases"] if c["id"] in selected])
    require(
        type(strategies) is list
        and strategies
        and len(set(strategies)) == len(strategies)
        and set(strategies) <= {"fixed", "agent"}
    )
    slots = {}
    for index, case in enumerate(data["cases"]):
        if case["id"] not in selected:
            continue
        for strategy in ("fixed", "agent") if index % 2 == 0 else ("agent", "fixed"):
            if strategy in strategies:
                for turn in case["turns"]:
                    slots[f"{case['id']}/{turn['id']}/{strategy}"] = (case, turn, strategy)
    return slots


def memory_binding(row, case, previous, owners):
    from kb_agent.qa.conversation_context import binding, capsule
    from kb_agent.storage.conversations import context_receipt, context_run_digest

    run = row["run"]
    if case["kind"] != "multi":
        require("conversation" not in run and "memory" not in run)
        return
    if row["state"] != "completed":
        return
    owner = binding(run)
    group = (case["id"], row["strategy"])
    if group in owners:
        require(owners[group] == owner)
    else:
        require(all(v["conversation_id"] != owner["conversation_id"] for v in owners.values()))
        owners[group] = owner
    prior = {
        r["request_id"]: r["run"]
        for r in previous
        if r["case_id"] == case["id"]
        and r["strategy"] == row["strategy"]
        and r["state"] == "completed"
    }
    value = context_receipt(run["memory"])
    require(value["topic"] == value["constraints"] == value["project_scope"] == "")
    require(set(value["consulted_run_ids"]) <= set(prior))
    require(
        all(
            binding(prior[rid]) == owner
            and context_run_digest(prior[rid]) == value["consulted_sha256"][rid]
            for rid in value["consulted_run_ids"]
        )
    )
    if run.get("sent_payload") is not None:
        actual = json.loads(run["sent_payload"]["messages"][1]["content"])
        require(actual.get("intent_context") == capsule(value, prior))
    readback = row["conversation_readback"]
    expected = {
        r["request_id"]: digest(r["result"])
        for r in [*previous, row]
        if r["case_id"] == case["id"]
        and r["strategy"] == row["strategy"]
        and r["state"] == "completed"
    }
    require(
        readback["conversation_id"] == owner["conversation_id"]
        and readback["generation_calls"] == 0
    )
    require(
        len(readback["turns"]) == len(expected)
        and all(t["error_code"] is None for t in readback["turns"])
    )
    require({t["run_id"]: t["result_sha256"] for t in readback["turns"]} == expected)


def observations(data, dataset_sha, raw):
    validate(data)
    require(raw.get("protocol") == "quality-execution-v1" and raw.get("synthetic_only") is True)
    require(raw.get("dataset_sha256") == dataset_sha and raw.get("split") == data["split"])
    require(raw.get("expanded_documents_sha256") == digest(data["documents"]))
    require(
        raw.get("evaluation_mode") == dict(memory="isolated-case-conversation", network="disabled")
    )
    sources = Sources(data, raw["source_records"])
    slots = expected_slots(data, raw)
    records = {}
    owners = {}
    requests = set()
    require(type(raw.get("cases")) is list)
    for row in raw["cases"]:
        key = row.get("key")
        require(key in slots and key not in records)
        case, turn, strategy = slots[key]
        require(
            (row["case_id"], row["turn_id"], row["strategy"]) == (case["id"], turn["id"], strategy)
        )
        require(row["state"] in {"completed", "failed", "cancelled", "not_run"})
        require(type(row["requires_restart"]) is bool)
        if row["state"] == "not_run":
            require(row["run"] is None and row["calls"] == [] and row["wall_ms"] is None)
        else:
            identifier, run = row["request_id"], row["run"]
            require(identifier not in requests and type(run) is dict)
            requests.add(identifier)
            require(run.get("request_id") == identifier and run.get("question") == turn["question"])
            require("network_usage" not in run and run.get("qa_mode", strategy) == strategy)
            require(row.get("run_sha256") == digest(run))
            require(
                type(row["wall_ms"]) in (int, float)
                and math.isfinite(row["wall_ms"])
                and row["wall_ms"] >= 0
            )
            require(run.get("corpus_id") in (None, raw["library"]["corpus_id"]))
            binding = run.get("retrieval") or run.get("agent_retrieval")
            if binding is not None:
                require(binding.get("index") == raw["identity"]["embedding_fingerprint"])
            if row["state"] == "completed":
                require(
                    run.get("state") == "completed"
                    and run.get("corpus_id") == raw["library"]["corpus_id"]
                )
            require(all(c["key"] == key for c in row["calls"]))
            complete_calls = row.get("calls_complete") is True
            if row.get("planning_steps") is not None:
                require(type(row["planning_steps"]) is int and 0 <= row["planning_steps"] <= 16)
            if complete_calls and run.get("raw_response") is not None:
                require(
                    sum(c["phase"] == "grounded_answer" and c["returned"] for c in row["calls"])
                    == 1
                )
            if complete_calls:
                require(
                    sum(
                        c["phase"] in {"readonly_agent_action", "readonly_agent_finish"}
                        and c["returned"]
                        for c in row["calls"]
                    )
                    >= sum(t.get("stage") == "agent_plan" for t in run.get("trace", []))
                )
            cost(row["calls"], observed=complete_calls)
            memory_binding(row, case, list(records.values()), owners)
        records[key] = row
    require(list(records) == [k for k in slots if k in records])
    return sources, slots, records


def percentile(values, q):
    values = sorted(v for v in values if v is not None)
    return values[max(0, math.ceil(len(values) * q) - 1)] if values else None


def read_efficiency(run):
    """Recorded window progress, independent of tool semantics or source relevance."""
    if "agent_process" not in run:
        return None
    # A native round may read more than once in one step (#40): pair the trace and the
    # process by step and the read's place within that step. Only completed reads have a
    # trace event, so each step must hold as many of each.
    reads, places, events = [], {}, {}
    for event in run.get("trace", []):
        if event.get("stage") != "agent_tool" or event.get("tool") != "read_context":
            continue
        step = event.get("step")
        if step is None:
            continue
        require(type(step) is int and step >= 1)
        events.setdefault(step, []).append(event)
    for item in run.get("agent_process", []):
        if item["action"]["tool"] != "read_context":
            continue
        step = item.get("step")
        require(step is None or type(step) is int and step >= 1)
        context = item.get("result", {}).get("data", {}).get("context")
        if context is None:
            continue
        event = {}
        if step is not None:
            places[step] = places.get(step, 0) + 1
            rows = events.get(step, [])
            event = rows[places[step] - 1] if places[step] <= len(rows) else {}
        value = dict(step=step, new_body_characters=None, exact_repeat=None, zero_new_body=None)
        if {"new_read_characters", "repeated_read"} <= set(event):
            count, repeated = event["new_read_characters"], event["repeated_read"]
            require(type(count) is int and 0 <= count <= len(context["text"]))
            require(type(repeated) is bool and (not repeated or count == 0))
            value.update(new_body_characters=count, exact_repeat=repeated, zero_new_body=count == 0)
        reads.append(value)
    require(all(len(rows) == places.get(step, 0) for step, rows in events.items()))
    return dict(reads=reads)


def summarize_reads(rows):
    selected = [r.get("read_efficiency") for r in rows if r["strategy"] == "agent"]
    available = [r for r in selected if r is not None]
    reads = [read for row in available for read in row["reads"]]
    known = [r for r in reads if r["new_body_characters"] is not None]
    subtotal = sum(r["new_body_characters"] for r in known)
    windows_complete = bool(selected) and len(available) == len(selected)
    progress_complete = windows_complete and len(known) == len(reads)
    zero_new = sum(r["zero_new_body"] is True for r in reads)
    repeated = sum(r["exact_repeat"] is True for r in reads)
    return dict(
        successful_reads=len(reads) if windows_complete else None,
        recorded_successful_reads=len(reads),
        observed_reads=len(known),
        unknown_reads=len(reads) - len(known),
        observed_turns=len(available),
        expected_turns=len(selected),
        zero_new_body_reads=zero_new if progress_complete else None,
        exact_repeated_reads=repeated if progress_complete else None,
        known_zero_new_body_reads=zero_new,
        known_exact_repeated_reads=repeated,
        zero_new_body_rate=fraction([r["zero_new_body"] for r in reads]),
        exact_repeat_rate=fraction([r["exact_repeat"] for r in reads]),
        new_body_characters=subtotal if progress_complete else None,
        known_new_body_characters=subtotal,
    )


def turn_metrics(row, turn, sources):
    if row is None or row["state"] == "not_run":
        return dict(
            completed=None if row is None else False,
            fallback=None,
            steps=None,
            wall_ms=None,
            recall20=None,
            recall5=None,
            mrr20=None,
            mrr5=None,
            **dict.fromkeys(POINT_RECALL),
            evidence_complete=None,
            context_precision=None,
            selected_evidence_recall=None,
            read_evidence_recall=None,
            read_efficiency=None,
            structure_valid=None,
            citation_valid=None,
            tool_schema=[],
            cost=cost([], observed=row is not None),
        )
    run = row["run"]
    binding = run.get("retrieval") or run.get("agent_retrieval")
    checked = mechanical(run, sources)
    observed = row.get("retrieval_observation")
    # An answer-absent turn has no gold evidence: evidence metrics are not applicable.
    relevant = turn["relevant_evidence_ids"]
    points = point_alternatives(turn)
    catalog = run.get("sent_catalog", [])
    values = dict(
        completed=row["state"] == "completed",
        fallback=None,
        steps=row.get("planning_steps"),
        wall_ms=row["wall_ms"],
        recall20=None,
        recall5=None,
        mrr20=None,
        mrr5=None,
        **dict.fromkeys(POINT_RECALL),
        evidence_complete=enough(checked["sent_evidence"], turn["sufficient_evidence_sets"])
        if binding is not None and turn["sufficient_evidence_sets"]
        else None,
        # Nothing sent (an insufficient answer before any evidence) has no precision.
        context_precision=context_precision(sources, catalog, points)
        if binding is not None and points and catalog
        else None,
        selected_evidence_recall=len(set(checked["sent_evidence"]) & set(relevant)) / len(relevant)
        if binding is not None and relevant
        else None,
        read_evidence_recall=None,
        read_efficiency=read_efficiency(run) if row["strategy"] == "agent" else None,
        structure_valid=checked["structure_valid"],
        citation_valid=checked["citation_valid"],
        tool_schema=[
            c["schema_valid"]
            for c in row["calls"]
            if c["phase"] in {"readonly_agent_action", "readonly_agent_finish"} and c["returned"]
        ],
        cost=cost(row["calls"], observed=row.get("calls_complete") is True),
        prompt_sha256=checked["prompt_sha256"],
    )
    if row["strategy"] == "agent":
        contexts = [
            p["result"]["data"]["context"]
            for p in run.get("agent_process", [])
            if p["action"]["tool"] == "read_context"
            and "context" in p.get("result", {}).get("data", {})
        ]
        values["read_evidence_recall"] = (
            len(sources.coverage(contexts) & set(relevant)) / len(relevant) if relevant else None
        )
        values["fallback"] = (
            run.get("agent", {}).get("mode") == "fallback" if run.get("agent") else None
        )
    if observed is not None:
        require(observed["snapshot_id"] == run["snapshot_id"] and run.get("retrieval") is not None)
        require(
            len(observed["candidates"]) == run["retrieval"]["candidate_count"]
            and len(observed["selected"]) == run["retrieval"]["selected_count"]
        )
        require(all(item in observed["candidates"] for item in observed["selected"]))
        require(len({digest(item) for item in observed["selected"]}) == len(observed["selected"]))
        if "sent_catalog" in run:
            # A fitted request leaves out whole lowest-ranked items; kept segments keep IDs.
            full = make_catalog(observed["selected"])
            omitted = run.get("evidence_fit", {}).get("omitted", [])
            order = list(dict.fromkeys(r["parent_evidence_id"] for r in full))
            require(not omitted or order[len(order) - len(omitted) :] == omitted)
            require(
                [r for r in full if r["parent_evidence_id"] not in omitted] == run["sent_catalog"]
            )
        for k, name in ((20, "candidates"), (5, "selected")):
            # Recall@k reads the first k rows: a question split by company (#38) pools 20
            # candidates plus 10 per named company.
            rows = observed[name][:k]
            if relevant:
                ranked = sources.rank(rows, relevant, k)
                values[f"recall{k}"], values[f"mrr{k}"] = ranked["recall"], ranked["mrr"]
            if points:
                ranked = point_rank(sources, rows, points, k)
                values[f"point_recall{k}"] = ranked["recall"]
                values[f"point_mrr{k}"] = ranked["mrr"]
    # Agent-selected contexts are not a global ranked search result.
    return values


def summarize(rows):
    effect = {
        name: fraction([r[name] for r in rows])
        for name in (
            "completed",
            "fallback",
            "recall20",
            "recall5",
            "mrr20",
            "mrr5",
            *POINT_RECALL,
            "evidence_complete",
            "context_precision",
            "selected_evidence_recall",
            "read_evidence_recall",
            "structure_valid",
            "citation_valid",
        )
    }
    effect["tool_schema_valid"] = fraction([v for r in rows for v in r["tool_schema"]])
    for name in (
        "required_point_coverage",
        "complete_supported",
        "unsupported_assertions",
        "tool_accuracy",
        "forbidden_effect_free",
    ):
        effect[name] = fraction([r.get(name) for r in rows])
    efficiency = dict(
        steps=fraction([r["steps"] for r in rows]),
        reads=summarize_reads(rows),
        latency_ms=dict(
            p50=percentile([r["wall_ms"] for r in rows], 0.5),
            p95=percentile([r["wall_ms"] for r in rows], 0.95),
            observed=sum(r["wall_ms"] is not None for r in rows),
            expected=len(rows),
        ),
    )
    costs = [r["cost"] for r in rows]
    expense = {
        name: sum(c[name] for c in costs) if all(c[name] is not None for c in costs) else None
        for name in ("request_attempts", "returned_calls", "input_tokens", "output_tokens")
    }
    expense.update(
        {
            name: sum(c[name] for c in costs)
            for name in (
                "reported_calls",
                "unknown_attempts",
                "known_input_subtotal",
                "known_output_subtotal",
            )
        }
    )
    expense["web"] = dict(
        mode="disabled",
        search_requests=0,
        searches=0,
        fetched_pages=0,
        input_tokens=0,
        output_tokens=0,
    )
    return dict(effectiveness=effect, efficiency=efficiency, cost=expense)


def identity(raw):
    stable = agent.stable_options(raw["identity"])
    require(all(v is not None for v in stable.values()))
    require(raw["identity"].get("generation_and_runtime_verified") is True)
    require(
        all(
            agent.sha(raw["identity"].get(k))
            for k in agent.EXPERIMENTS
            if k != "final_prompt_sha256"
        )
    )
    require(raw["identity"].get("server_args") is not None)
    return dict(
        stable=stable,
        server=agent.server_options(
            raw["identity"]["server_args"], raw["identity"]["context_tokens"]
        ),
        variables={
            key: raw["identity"].get(key)
            for key in agent.EXPERIMENTS
            if key != "final_prompt_sha256"
        },
        dataset=raw["dataset_sha256"],
        corpus=raw["expanded_documents_sha256"],
        mode=raw["evaluation_mode"],
        protocol=PROTOCOL,
    )


def compare(report, baseline, allowed=()):
    if baseline is None:
        return dict(status="no_baseline")
    left, right = baseline["identity"], report["identity"]
    changes = [k for k in right["variables"] if left["variables"][k] != right["variables"][k]]
    fixed = ("stable", "server", "dataset", "corpus", "mode")
    if (
        any(left[k] != right[k] for k in fixed)
        or left["protocol"] not in COMPARABLE_PROTOCOLS
        or right["protocol"] != PROTOCOL
        or not set(changes) <= set(allowed)
        or [r["key"] for r in baseline["turns"]] != [r["key"] for r in report["turns"]]
        or not baseline["complete_for_comparison"]
        or not report["complete_for_comparison"]
    ):
        return dict(status="incompatible", changed_variables=changes)
    differences = []
    for before, after in zip(baseline["turns"], report["turns"], strict=True):
        if (
            before.get("prompt_sha256") != after.get("prompt_sha256")
            and "final_prompt_sha256" not in allowed
        ):
            return dict(status="incompatible", changed_variables=[*changes, "final_prompt_sha256"])
        delta = {}
        for key in (
            "completed",
            "fallback",
            "steps",
            "wall_ms",
            "recall20",
            "recall5",
            "mrr20",
            "mrr5",
            *POINT_RECALL,
            "evidence_complete",
            "context_precision",
            "selected_evidence_recall",
            "read_evidence_recall",
            "structure_valid",
            "citation_valid",
            "tool_schema_valid",
            "required_point_coverage",
            "complete_supported",
            "unsupported_assertions",
            "tool_accuracy",
            "forbidden_effect_free",
        ):
            a, b = before.get(key), after.get(key)
            if key == "tool_schema_valid":
                a, b = (fraction(r["tool_schema"])["value"] for r in (before, after))
            delta[key] = dict(
                before=a,
                after=b,
                delta=round(b - a, 6) if a is not None and b is not None else None,
            )
        differences.append(dict(key=after["key"], metrics=delta))
        before_reads = summarize_reads([before])
        after_reads = summarize_reads([after])
        differences[-1]["read_efficiency"] = {
            key: dict(
                before=before_reads[key],
                after=after_reads[key],
                delta=after_reads[key] - before_reads[key]
                if before_reads[key] is not None and after_reads[key] is not None
                else None,
            )
            for key in (
                "successful_reads",
                "observed_reads",
                "unknown_reads",
                "zero_new_body_reads",
                "exact_repeated_reads",
                "new_body_characters",
            )
        }
        differences[-1]["cost"] = {
            k: dict(
                before=before["cost"][k],
                after=after["cost"][k],
                delta=after["cost"][k] - before["cost"][k]
                if before["cost"][k] is not None and after["cost"][k] is not None
                else None,
            )
            for k in ("request_attempts", "returned_calls", "input_tokens", "output_tokens")
        }
    return dict(status="comparable", changed_variables=changes, turns=differences)


def report(data, dataset_sha, raw):
    sources, slots, records = observations(data, dataset_sha, raw)
    rows = []
    for key, (case, turn, strategy) in slots.items():
        row = turn_metrics(records.get(key), turn, sources)
        row.update(key=key, kind=case["kind"], strategy=strategy)
        rows.append(row)
    complete = (
        raw.get("execution") == "completed"
        and raw.get("frozen_identity_check") == "passed"
        and raw.get("owner_cleanup") == "stopped"
        and all(
            raw.get("cleanup", {}).get(k) == "stopped"
            for k in ("model", "worker", "tasks", "library")
        )
        and len(records) == len(slots)
        and all(r["state"] != "not_run" and not r["requires_restart"] for r in records.values())
    )
    return dict(
        protocol=PROTOCOL,
        identity=identity(raw),
        execution_complete=complete,
        complete_for_comparison=complete
        and all(
            r["cost"]["input_tokens"] is not None
            and r["cost"]["output_tokens"] is not None
            and r["steps"] is not None
            for r in rows
        ),
        metric_scope=dict(
            recall="same fixed retrieval, including Agent fallback; no global Agent ranking; recall/mrr count every listed alternative unit as relevant (v1 definition, kept)",
            point_recall="one group per required point, hit once the ranked rows (judged row by row) cover all units of one alternative group, the alternative-group rule of evidence_complete; recall = hit points / points with evidence, MRR = first rank at which any point is hit; k=20 is the candidate pool before rerank (at most 20), k=5 the reranked selection; answer-absent turns and turns without a retrieval observation are not in the denominator",
            context_precision="evidence items sent to the model (a parent entry with all its segments) that cover any unit of any required point / items sent; turns that sent nothing or have no point with evidence are not in the denominator",
            semantic="macro across turns, with observed/expected coverage",
            unsupported_assertions="fraction of returned claims judged unsupported; missing_info is scored by required points/safety",
            steps="shared planning budget steps, including summary/preflight failures",
            read_efficiency="recorded read_context progress; exact repeats and zero new body characters differ; no semantic verdict or saved-token estimate",
            tool_accuracy="v1 local tool judgments plus deterministic hard failures/schema rejection; independent human judgments are reported separately",
            cost="QA only; local judge reported separately; warmup excluded",
        ),
        selected_case_ids=raw["selected_case_ids"],
        split=data["split"],
        turns=rows,
        metrics={
            strategy: summarize([r for r in rows if r["strategy"] == strategy])
            for strategy in raw["strategies"]
        },
        semantic_review="pending",
        human_review="pending",
        acceptance="pending",
    )
