"""Start the ordinary gRPC engine with retrieval observations and a generation spend limit.

Use only on an isolated public evaluation library. All observations stay in the given
local directory. A model call of unknown cost retains its full reservation on restart.
"""

import argparse
import hashlib
import json
import sqlite3
import sys
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.evaluation.public_recording import observed_retrieval  # noqa: E402
from kb_agent.grpc_service import serve  # noqa: E402
from kb_agent.grpc_service.servicer import EngineServicer  # noqa: E402
from kb_agent.llm.gateway import GatewayError  # noqa: E402
from kb_agent.llm.openai_compatible import OpenAICompatibleGateway  # noqa: E402
from knowtrace.engine.v1 import engine_pb2 as pb  # noqa: E402


def text_sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class GenerationBudget:
    # Conservative ceilings in millionths of a yuan per token (peak, no cache discount).
    # https://api-docs.deepseek.com/zh-cn/quick_start/pricing/
    input_rate = 3
    output_rate = 12

    def __init__(self, path, limit_cny):
        self.path = path
        self.limit = int(Decimal(str(limit_cny)) * 1_000_000)
        if self.limit <= 0:
            raise ValueError("A positive budget is required")
        with sqlite3.connect(path) as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS calls(id INTEGER PRIMARY KEY, amount INTEGER NOT NULL, settled INTEGER NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS policy(id INTEGER PRIMARY KEY CHECK(id=1), "
                "limit_micro_cny INTEGER NOT NULL, reconciliation INTEGER NOT NULL DEFAULT 0)"
            )
            db.execute(
                "INSERT OR IGNORE INTO policy(id,limit_micro_cny) VALUES(1,?)", (self.limit,)
            )
            if db.execute("SELECT limit_micro_cny FROM policy").fetchone()[0] != self.limit:
                raise ValueError("Generation budget differs from the recorded limit")

    @classmethod
    def ceiling(cls, output_cap):
        # Independent of the local estimator: even a provider tokenizer mismatch
        # cannot exceed the advertised model context. The outgoing output cap is fixed.
        return 1_048_576 * cls.input_rate + output_cap * cls.output_rate

    def reserve(self, output_cap):
        ceiling = self.ceiling(output_cap)
        with sqlite3.connect(self.path) as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT reconciliation FROM policy").fetchone()[0]:
                raise GatewayError("LLM_TOKEN_BUDGET_EXCEEDED")
            spent = db.execute("SELECT COALESCE(SUM(amount),0) FROM calls").fetchone()[0]
            if spent + ceiling > self.limit:
                raise GatewayError("LLM_TOKEN_BUDGET_EXCEEDED")
            return db.execute("INSERT INTO calls(amount,settled) VALUES(?,0)", (ceiling,)).lastrowid

    def settle(self, call_id, meta):
        if meta.get("usage_source") != "provider":
            return
        it, ot = meta.get("usage_prompt_tokens"), meta.get("usage_completion_tokens")
        if not all(type(x) is int and x >= 0 for x in (it, ot)):
            return
        amount = it * self.input_rate + ot * self.output_rate
        with sqlite3.connect(self.path) as db:
            db.execute("BEGIN IMMEDIATE")
            reserved, settled = db.execute(
                "SELECT amount,settled FROM calls WHERE id=?", (call_id,)
            ).fetchone()
            if settled:
                raise ValueError("Generation call was already settled")
            db.execute("UPDATE calls SET amount=?, settled=1 WHERE id=?", (amount, call_id))
            if amount > reserved:
                db.execute("UPDATE policy SET reconciliation=1")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--observations", type=Path, required=True)
    p.add_argument("--budget-cny", type=Decimal, required=True)
    args = p.parse_args()
    root = args.observations
    root.mkdir(parents=True, exist_ok=True)
    settings = serve.load_settings(args.config)
    if (
        settings.model_alias != "deepseek-flash"
        or settings.llm_base_url.rstrip("/") != "https://api.deepseek.com"
        or settings.llm_provider != "openai_compatible"
        or settings.grpc_host != "127.0.0.1"
    ):
        p.error("This public evaluation budget is for loopback and the DeepSeek Flash API only")
    budget = GenerationBudget(root / "generation.sqlite3", args.budget_cny)
    parent_answer = EngineServicer.Answer
    parent_complete = OpenAICompatibleGateway.complete_bounded

    def answer(servicer, request, context):
        # Hash untrusted IDs before using them in local file names.
        key = text_sha(request.workspace_id + "\n" + request.request_id)
        row = dict(
            request_id=request.request_id,
            workspace_id=request.workspace_id,
            knowledge_base_ids=list(request.knowledge_base_ids),
            question_sha256=text_sha(request.question),
            history=[
                dict(
                    role=pb.Role.Name(t.role),
                    content_sha256=text_sha(t.content),
                    request_id=t.request_id,
                )
                for t in request.history
            ],
        )
        dest = root / (key + ".json")
        if not dest.exists():
            with dest.open("x", encoding="utf8") as stream:
                json.dump(row, stream)
        yield from parent_answer(servicer, request, context)

    def complete(gateway, payload, **kwargs):
        call_id = budget.reserve(payload["max_tokens"])
        response, metadata = parent_complete(gateway, payload, **kwargs)
        budget.settle(call_id, metadata)
        return response, metadata

    with (
        observed_retrieval(root / "retrieval"),
        patch.object(EngineServicer, "Answer", answer),
        patch.object(OpenAICompatibleGateway, "complete_bounded", complete),
        patch.object(sys, "argv", ["grpc", "--config", str(args.config)]),
    ):
        return serve.main()


if __name__ == "__main__":
    raise SystemExit(main())
