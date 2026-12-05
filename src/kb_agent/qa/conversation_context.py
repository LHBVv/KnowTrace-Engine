"""Local intent selection with bounded, transitive source validation."""

import json
import re
from copy import deepcopy

from kb_agent.grounding import instruction_marks
from kb_agent.grounding.followup_context import anchor_question_index, focused_query
from kb_agent.grounding.grounded_answer import (
    build_payload,
    claim_evidence_limit,
    resolve_answer,
)
from kb_agent.grounding.history_summary import validate_summary_receipt
from kb_agent.grounding.intent_context import canonical_context, fit_context
from kb_agent.grounding.prompt_guard import equivalent_payload
from kb_agent.grounding.qa_common import QAError
from kb_agent.grounding.support_check import replay_support
from kb_agent.qa.conversations import ConversationError
from kb_agent.storage.conversations import (
    ConversationStore,
    context_receipt,
    context_run_digest,
    identifier,
)
from kb_agent.storage.import_jobs import import_lock


def receipt(value):
    try:
        return context_receipt(value)
    except Exception:
        raise ConversationError("CONVERSATION_CONTEXT_UNAVAILABLE") from None


def binding(run):
    value = run.get("conversation")
    if type(value) is not dict or set(value) != {"conversation_id", "generation", "revision"}:
        raise ValueError
    identifier(value["conversation_id"])
    if any(type(value[k]) is not int or value[k] < 0 for k in ("generation", "revision")):
        raise ValueError
    return value


def capsule(data, runs):
    value = dict(
        version="conversation-intent-v1",
        topic=data["topic"],
        constraints=data["constraints"],
        recent_turns=[
            dict(
                question=runs[rid]["question"],
                answer=[c["text"] for c in runs[rid]["answer"]["claims"]],
            )
            for rid in data["recent_run_ids"]
        ],
        earlier_questions=[runs[rid]["question"] for rid in data["earlier_run_ids"]],
    )
    if data["version"] == 2:
        saved = data["summary"]
        summary = validate_summary_receipt(saved, [runs[rid] for rid in saved["source_run_ids"]])
        value.update(
            version="conversation-intent-v2",
            summary_turns=summary["result"]["turns"] if summary["retained"] else [],
        )
    return canonical_context(value)


class ContextReader:
    """One validation graph. Never recurse through a public result endpoint."""

    MAX_DEPTH, MAX_NODES, MAX_BYTES = 24, 64, 4 * 1024 * 1024

    def __init__(self, pipeline, *, guard=lambda: None):
        self.pipeline = pipeline
        self.guard = guard
        self.seen, self.visiting = {}, set()
        self.heights = {}
        self.attempted = set()
        self.bytes = 0

    def context(self, run, *, depth=0):
        self.guard()
        if "memory" not in run:
            return None
        try:
            owner = binding(run)
            data = receipt(run["memory"])
            for rid in data["consulted_run_ids"]:
                child = self.read(rid, owner, depth=depth + 1)
                if (
                    context_run_digest(child) != data["consulted_sha256"][rid]
                    or "memory" in child
                    and child["memory"]["project_scope"] != data["project_scope"]
                ):
                    raise ValueError
            return capsule(data, self.seen)
        except Exception as exc:
            if getattr(exc, "code", None) in {"QA_CANCELLED", "QA_TIMEOUT"}:
                raise
            raise ConversationError("CONVERSATION_CONTEXT_UNAVAILABLE") from None

    def read(self, run_id, owner, *, depth=0):
        self.guard()
        identifier(run_id)
        if run_id in self.visiting or depth > self.MAX_DEPTH:
            raise ConversationError("CONVERSATION_CONTEXT_UNAVAILABLE")
        if run_id in self.seen:
            if depth + self.heights[run_id] > self.MAX_DEPTH:
                raise ConversationError("CONVERSATION_CONTEXT_UNAVAILABLE")
            run = self.seen[run_id]
            self._owner(run, owner)
            return run
        if (
            run_id in self.attempted
            or len(self.attempted) >= self.MAX_NODES
            or self.bytes >= self.MAX_BYTES
        ):
            raise ConversationError("CONVERSATION_CONTEXT_UNAVAILABLE")
        self.attempted.add(run_id)
        self.visiting.add(run_id)
        try:
            run = self.pipeline.store.load(run_id)
            self.bytes += len(json.dumps(run, ensure_ascii=False).encode("utf-8"))
            if self.bytes > self.MAX_BYTES:
                raise ValueError
            self._owner(run, owner)
            if (
                run.get("state") != "completed"
                or run.get("corpus") != "library"
                or type(run.get("question")) is not str
                or not 1 <= len(run["question"].strip()) <= len(run["question"]) <= 1000
            ):
                raise ValueError
            memory = self.context(run, depth=depth)
            view = self.pipeline._raw_historical_access(run, memory=memory)
            local = view.local_run if view is not None else run
            if self.pipeline.library_access.needs_review(local):
                raise ValueError
            if view is None:
                self._local_answer(run, memory)
            else:
                view.check()
            self.guard()
            parents = run.get("memory", {}).get("consulted_run_ids", [])
            self.heights[run_id] = max((1 + self.heights[rid] for rid in parents), default=0)
            self.seen[run_id] = run
            return run
        except Exception as exc:
            if getattr(exc, "code", None) in {"QA_CANCELLED", "QA_TIMEOUT"}:
                raise
            raise ConversationError("CONVERSATION_CONTEXT_UNAVAILABLE") from None
        finally:
            self.visiting.remove(run_id)

    @staticmethod
    def _owner(run, expected):
        actual = binding(run)
        if any(actual[k] != expected[k] for k in ("conversation_id", "generation")):
            raise ValueError

    @staticmethod
    def _local_answer(run, memory):
        catalog = run["sent_catalog"]
        if catalog:
            payload = run["sent_payload"]
            expected = build_payload(
                run["question"],
                catalog,
                payload["model"],
                payload["max_tokens"],
                memory=memory,
                evidence_limit=claim_evidence_limit(payload),
                calculations=json.loads(payload["messages"][1]["content"]).get("calculations"),
                instruction_marks=json.loads(payload["messages"][1]["content"]).get(
                    instruction_marks.VERSION_KEY
                )
                or False,
            )
            if not equivalent_payload(payload, expected):
                raise ValueError
            answer = resolve_answer(
                run["raw_response"], catalog, payload, _payload_builder=lambda *args: expected
            )
            answer = replay_support(answer, catalog, run)
            original = run["answer"]
            if any(
                answer[k] != original[k]
                for k in ("status", "missing_info", "reference_check", "semantic_review")
            ) or len(answer["claims"]) != len(original["claims"]):
                raise ValueError
            for a, b in zip(answer["claims"], original["claims"], strict=True):
                if any(a[k] != b[k] for k in ("text", "kind", "evidence_ids")):
                    raise ValueError
        elif run["answer"].get("status") != "insufficient" or run["answer"].get("claims") != []:
            raise ValueError


def terms(text):
    words = set(re.findall(r"[a-z0-9]+", text.lower()))
    for phrase in re.findall(r"[\u4e00-\u9fff]+", text):
        words.update(phrase[i : i + 2] for i in range(len(phrase) - 1))
    return words


class ConversationContext:
    def __init__(self, pipeline, owner, metadata, selected, skipped, guard):
        self.pipeline, self.owner = pipeline, dict(owner)
        self.guard = guard
        self.data = dict(
            version=1,
            project_scope=metadata["project_scope"],
            topic=metadata["topic"],
            constraints=metadata["constraints"],
            consulted_run_ids=[r["request_id"] for r in selected],
            consulted_sha256={r["request_id"]: context_run_digest(r) for r in selected},
            recent_run_ids=[r["request_id"] for r in selected[-3:]],
            earlier_run_ids=[r["request_id"] for r in selected[:-3]],
        )
        self.runs = {r["request_id"]: r for r in selected}
        self.report = dict(
            available=len(selected), skipped=skipped, final_retained=len(selected), final_dropped=0
        )

    @classmethod
    def capture(cls, pipeline, owner, question, *, guard=lambda: None):
        guard()
        with (
            import_lock(pipeline.settings.data_dir),
            ConversationStore(pipeline.settings.data_dir) as store,
        ):
            metadata = store.get(owner["conversation_id"])
            if any(metadata[k] != owner[k] for k in owner):
                raise ConversationError("CONVERSATION_CHANGED")
            candidates = store.turns(owner["conversation_id"], limit=20)
            recent, skipped = [], 0
            reader = ContextReader(pipeline, guard=guard)
            for item in reversed(candidates):
                guard()
                try:
                    recent.append(reader.read(item["run_id"], owner, depth=1))
                except ConversationError:
                    skipped += 1
            recent.reverse()
            latest = recent[-3:]
            query_terms = terms(question + " " + metadata["topic"])
            ranked = sorted(
                enumerate(recent[:-3]),
                key=lambda pair: (len(query_terms & terms(pair[1]["question"])), pair[0]),
                reverse=True,
            )
            older = [(i, run) for i, run in ranked[:3] if query_terms & terms(run["question"])]
            anchor = anchor_question_index(
                question,
                topic=metadata["topic"],
                recent_questions=[run["question"] for run in recent],
            )
            if anchor is not None and anchor < len(recent) - 3 and anchor not in dict(older):
                older = older[:2] + [(anchor, recent[anchor])]
            older.sort(key=lambda pair: pair[0])
            selected = [r for _, r in older] + latest
            result = cls(pipeline, owner, metadata, selected, skipped, guard)
            result.compress()
            result.check()
            return result

    def context(self):
        return capsule(self.data, self.runs)

    def attach_summary(self, value):
        """Attach one independently budgeted reply; never generate or retry here."""
        self.check()
        try:
            if self.data["version"] != 1 or value["source_run_ids"] != self.data["earlier_run_ids"]:
                raise ValueError
            summary = validate_summary_receipt(
                value, [self.runs[rid] for rid in self.data["earlier_run_ids"]]
            )
            self.data = receipt(dict(self.data, version=2, earlier_run_ids=[], summary=summary))
        except Exception:
            raise ConversationError("CONVERSATION_CONTEXT_UNAVAILABLE") from None
        self.check()
        # The UI counts projected history entries, not all consulted dependencies.
        count = len(self.data["recent_run_ids"]) + len(self.context()["summary_turns"])
        self.report.update(available=count, final_retained=count, final_dropped=0)
        self.compress()

    def compress(self):
        """Fit the selected history into ``history_token_budget`` tokens (#42); 0 is off.

        Deterministic, no model call, in this order until the intent context fits: the
        oldest recent turn keeps only its question (it joins the earlier questions, room
        permitting, else the oldest earlier question goes first); then earlier questions
        go, oldest first; with a summary, the whole summary goes; then the oldest recent
        turns go. Topic, constraints and the latest turn always stay, even over budget.
        Only the run ID lists change, so the saved receipt rebuilds the same context and
        every consulted run stays a dependency.
        """
        settings = getattr(self.pipeline, "settings", None)
        budget = getattr(settings, "history_token_budget", 0)
        if not budget:
            return
        from kb_agent.llm.input_tokens import count_text_tokens

        def tokens():
            text = json.dumps(self.context(), ensure_ascii=False, separators=(",", ":"))
            return count_text_tokens(text, settings)

        data, compressed, dropped = self.data, 0, 0
        while tokens()[0] > budget:
            recent, earlier = data["recent_run_ids"], data["earlier_run_ids"]
            summary = data.get("summary")
            if data["version"] == 1 and len(recent) > 1 and len(earlier) < 3:
                earlier.append(recent.pop(0))
                compressed += 1
            elif data["version"] == 1 and earlier:
                earlier.pop(0)
                dropped += 1
            elif summary is not None and summary["retained"]:
                dropped += len(self.context()["summary_turns"])
                summary["retained"] = False
            elif len(recent) > 1:
                recent.pop(0)
                dropped += 1
            else:
                break
        count, source = tokens()
        retained = len(data["recent_run_ids"]) + len(data["earlier_run_ids"])
        retained += len(self.context().get("summary_turns", []))
        self.report.update(
            history_budget=budget,
            history_tokens=count,
            history_counter=source,
            compressed=self.report.get("compressed", 0) + compressed,
            budget_dropped=self.report.get("budget_dropped", 0) + dropped,
            final_retained=retained,
            final_dropped=self.report["available"] - retained,
        )

    def check(self):
        self.guard()
        with ConversationStore(self.pipeline.settings.data_dir) as store:
            current = store.get(self.owner["conversation_id"])
            if (
                any(current[k] != self.owner[k] for k in self.owner)
                or current["project_scope"] != self.data["project_scope"]
            ):
                raise ConversationError("CONVERSATION_CHANGED")
        reader = ContextReader(self.pipeline, guard=self.guard)
        for rid in self.data["consulted_run_ids"]:
            current = reader.read(rid, self.owner, depth=1)
            if context_run_digest(current) != self.data["consulted_sha256"][rid]:
                raise ConversationError("CONVERSATION_CONTEXT_UNAVAILABLE")
        # Receipt reconstruction is additional to (never a substitute for) source validity checks.
        try:
            capsule(receipt(self.data), reader.seen)
        except Exception:
            raise ConversationError("CONVERSATION_CONTEXT_UNAVAILABLE") from None
        self.guard()

    def retrieval_query(self, question, names=None):
        return focused_query(
            question,
            topic=self.data["topic"],
            recent_questions=[self.runs[rid]["question"] for rid in self.data["consulted_run_ids"]],
            names=names,
        )

    def fit(self, build, *, token_limit, deadline, cancelled, final=False):
        self.check()
        selected, payload, report = fit_context(
            self.context(),
            build,
            lambda value: self.pipeline.gateway.measure_bounded(
                value, token_limit=token_limit, deadline=deadline, cancelled=cancelled
            ),
        )
        if final:
            for source, field in (
                ("recent_turns", "recent_run_ids"),
                ("earlier_questions", "earlier_run_ids"),
            ):
                self.data[field] = self.data[field][report["removed"][source] :]
            if report["removed"].get("summary_turns"):
                self.data["summary"]["retained"] = False
            if capsule(self.data, self.runs) != selected:
                raise QAError("会话上下文选择不一致")
            self.report["final_retained"] = (
                len(self.data["recent_run_ids"])
                + len(self.data["earlier_run_ids"])
                + len(selected.get("summary_turns", []))
            )
            self.report["final_dropped"] = self.report["available"] - self.report["final_retained"]
        self.check()
        return selected, payload

    def value(self):
        return deepcopy(receipt(self.data))
