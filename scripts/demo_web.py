"""Run the existing engine UI with fictional evidence and preset answers, without models."""

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import uvicorn
from fastapi.responses import JSONResponse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.api.app import create_app
from kb_agent.config import LocalSettings
from kb_agent.domain.evidence import Evidence, SourceReference
from kb_agent.grounding.grounded_answer import make_catalog

QUESTION = "示例科技2025年和2024年的营业收入分别是多少？"
PARTIAL_QUESTION = "示例科技2025年的营业收入与净利润分别是多少？"
BANNER = "界面演示：资料与回答均为自编预设，未调用检索模型或生成模型。"
RECORDS = [
    dict(
        source_id="synthetic-demo-2025",
        source="示例科技2025年度报告（自编）",
        location="第12页 · 主要财务数据 · 合并口径",
        page=12,
        text="完全自编的界面演示数据：示例科技2025年度合并营业收入为12,000万元。",
    ),
    dict(
        source_id="synthetic-demo-2024",
        source="示例科技2024年度报告（自编）",
        location="第10页 · 主要财务数据 · 合并口径",
        page=10,
        text="完全自编的界面演示数据：示例科技2024年度合并营业收入为10,000万元。",
    ),
]


class DemoRetrieval:
    """Return only the two in-memory fictional paragraphs; never open an index."""

    ready = False

    def start(self):
        self.ready = True

    def close(self):
        self.ready = False

    def retrieve(self, question):
        catalog = make_catalog(
            [
                dict(text=row["text"], metadata={k: v for k, v in row.items() if k != "text"})
                for row in RECORDS
            ]
        )
        evidence = [
            asdict(
                Evidence(
                    entry["id"],
                    entry["parent_evidence_id"],
                    hashlib.sha256(entry["text"].encode()).hexdigest(),
                    entry["text"],
                    SourceReference.from_record(record),
                    "source_record",
                    entry["parent_text_sha256"],
                    entry["start"],
                    entry["end"],
                    (),
                )
            )
            for entry, record in zip(catalog, RECORDS, strict=True)
        ]
        return dict(snapshot_id=uuid4().hex, catalog=catalog, evidence=evidence)


class DemoGateway:
    """Respond only to the documented demo questions; no SDK, model or HTTP client."""

    def ready(self):
        return True

    def complete_with_metadata(self, payload):
        request = json.loads(payload["messages"][1]["content"])
        question = request["question"]
        evidence = request["evidence"]
        if question in {QUESTION, PARTIAL_QUESTION}:
            claims = [
                dict(
                    text="示例科技2025年度合并营业收入为12,000万元。",
                    kind="fact",
                    evidence_ids=[evidence[0]["id"]],
                )
            ]
            missing = ["演示资料未提供2025年度净利润。"]
            if question == QUESTION:
                claims.append(
                    dict(
                        text="示例科技2024年度合并营业收入为10,000万元。",
                        kind="fact",
                        evidence_ids=[evidence[1]["id"]],
                    )
                )
                missing = []
            answer = dict(status="supported", claims=claims, missing_info=missing)
        else:
            answer = dict(
                status="insufficient",
                claims=[],
                missing_info=["此演示只预设页面前两个财务问题，不运行真实模型。"],
            )
        return dict(
            choices=[dict(finish_reason="stop", message=dict(content=json.dumps(answer)))],
            usage=dict(prompt_tokens=0, completion_tokens=0),
        ), dict(
            input_tokens=0,
            output_budget=payload["max_tokens"],
            context_tokens=4096,
            preflight_ms=0,
            generation_ms=0,
        )

    def complete_bounded(self, payload, *, observer=None, **kwargs):
        return self.complete_with_metadata(payload)


def create_demo_app(data_dir, *, port=8765):
    settings = LocalSettings(
        data_dir=Path(data_dir),
        api_port=port,
        retrieval_profile="legacy-small",
        rerank_enabled=False,
        tracing="off",
    )
    app = create_app(settings, worker=DemoRetrieval(), gateway=DemoGateway())

    @app.middleware("http")
    async def label_demo(request, call_next):
        response = await call_next(request)
        if request.url.path != "/ready" or response.status_code != 200:
            return response
        body = b"".join([part async for part in response.body_iterator]).decode("utf-8")
        headers = {key: value for key, value in response.headers.items() if key != "content-length"}
        metadata = json.loads(body)
        metadata["demo"] = "synthetic-financial-v1"
        return JSONResponse(metadata, headers=headers)

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    # Every launch gets a fresh directory. No existing settings, keys, documents or
    # corpus are loaded, and no fixture or model response is fetched from the network.
    with TemporaryDirectory(prefix="knowtrace-synthetic-demo-") as directory:
        app = create_demo_app(directory, port=args.port)
        print(BANNER, flush=True)
        print(QUESTION, flush=True)
        print(PARTIAL_QUESTION, flush=True)
        uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
