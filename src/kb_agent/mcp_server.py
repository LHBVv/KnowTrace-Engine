"""MCP server (K6): the library's evidence-grounded search as one read-only tool.

``search_filings`` runs the engine's own retrieval over the configured library (the same
company and report-period filter, fusion and reranking as the fixed flow) and returns each
evidence item with its source file, location and text. Nothing is generated, written or sent
anywhere; the answer is the client model's job, and the sources let it cite. A client such as
Claude Desktop or Claude Code starts the server over stdio::

    python -m kb_agent mcp --config <settings.toml> --public-library

or, for a client on another process or container (#93), over streamable HTTP::

    python -m kb_agent mcp --config <settings.toml> --public-library --transport http

HTTP is stateless with plain JSON replies (one read-only tool keeps no session state) and
listens on loopback by default; binding any other address needs the host names clients
will use (``--allowed-host``), so DNS-rebinding protection is never off.

MCP adds no outbound permission. A client may run on a cloud model, so whatever the tool
returns leaves the machine: the server starts only for a library its operator declares to
hold public or self-made material (``--public-library``), never private filings.
"""

import argparse
import contextlib
import sys
from pathlib import Path

from pydantic import BaseModel, Field

MAX_QUESTION = 1000
TOP_K_MAX = 10
INSTRUCTIONS = (
    "KnowTrace 资料库检索：search_filings 按问题检索已导入的上市公司公告，返回带出处的证据"
    "（文件名、位置、原文）。只读，不生成答案；回答时请逐条注明出处，证据里没有的不要补。"
)


class Evidence(BaseModel):
    evidence_id: str = Field(description="本次检索内的证据编号，如 E1")
    text: str = Field(description="原文片段")
    source: str = Field(description="来源文件名")
    location: str = Field(description="在文件里的位置，如第 3 页")
    page: int | None = Field(default=None, description="页码，没有时为空")


class SearchResult(BaseModel):
    question: str
    evidence: list[Evidence]


def search_result(question, result):
    """The tool's answer from an engine RetrievalResult; text and provenance only.

    A long evidence item is sent to the answer model in several segments (E1.S1, E1.S2); a
    client asked for ``top_k`` items, so the segments of one item, which are contiguous, are
    joined back into one, in rank order.
    """
    joined = {}
    for item in result.evidence:
        parent = getattr(item, "parent_evidence_id", item.evidence_id)
        if parent in joined:
            joined[parent]["text"] += item.text
            continue
        joined[parent] = dict(
            evidence_id=parent,
            text=item.text,
            source=item.source.source,
            location=item.source.location,
            page=item.source.page,
        )
    return SearchResult(question=question, evidence=[Evidence(**e) for e in joined.values()])


def build_server(search):
    """The MCP server around ``search(question, top_k)``, which returns a RetrievalResult.

    The search is injected so the protocol side is tested without a library or models.
    """
    from mcp.server import MCPServer
    from mcp.types import ToolAnnotations

    server = MCPServer("KnowTrace", instructions=INSTRUCTIONS)

    @server.tool(
        annotations=ToolAnnotations(
            title="检索公告（带出处）",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def search_filings(question: str, top_k: int = 5) -> SearchResult:
        """检索资料库里的上市公司公告，返回最相关的证据及其出处（文件名、位置、原文）。

        question：要查的问题，写明公司和年份更准，如“宁德时代 2025 年营业收入”。
        top_k：返回几条证据，1 到 10，默认 5。
        """
        question = question.strip()
        if not 1 <= len(question) <= MAX_QUESTION:
            raise ValueError(f"question 应为 1 到 {MAX_QUESTION} 个字符")
        if type(top_k) is not int or not 1 <= top_k <= TOP_K_MAX:
            raise ValueError(f"top_k 应为 1 到 {TOP_K_MAX}")
        return search_result(question, search(question, top_k))

    return server


LOOPBACK = ("127.0.0.1", "localhost", "::1")


def http_app(server, *, host="127.0.0.1", allowed_hosts=()):
    """#93: the same server as a streamable HTTP app at ``/mcp``, stateless, JSON replies.

    On loopback the SDK's DNS-rebinding protection allows only loopback host names; given
    ``allowed_hosts`` (e.g. ``engine:8001`` in Compose), only those, and no browser origin.
    """
    from mcp.server.transport_security import TransportSecuritySettings

    security = (
        TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=list(allowed_hosts),
            allowed_origins=[],
        )
        if allowed_hosts
        else None
    )
    return server.streamable_http_app(
        stateless_http=True, json_response=True, transport_security=security, host=host
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="kb_agent mcp", description="KnowTrace MCP 服务端：只读的带出处检索（stdio 或 HTTP）"
    )
    parser.add_argument("--config", type=Path, required=True, help="资料库的 TOML 配置")
    parser.add_argument(
        "--public-library",
        action="store_true",
        help="确认这个库里只有公开或自编资料（检索结果会交给客户端的模型，可能在云端）",
    )
    parser.add_argument("--transport", choices=("stdio", "http"), default="stdio")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP 监听地址，默认只在本机")
    parser.add_argument("--port", type=int, default=8001, help="HTTP 端口，默认 8001")
    parser.add_argument(
        "--allowed-host",
        action="append",
        default=[],
        help="客户端访问时用的主机名（如 engine:8001），监听本机以外的地址时必填，可重复",
    )
    args = parser.parse_args(argv)
    if not args.public_library:
        print(
            "未启动：MCP 客户端可能使用云端模型，检索结果会离开本机。"
            "确认资料库只含公开或自编资料后，加 --public-library 再启动。",
            file=sys.stderr,
        )
        return 2
    if args.transport == "http" and args.host not in LOOPBACK and not args.allowed_host:
        print(
            "未启动：监听本机以外的地址时，必须用 --allowed-host 写明客户端访问用的主机名，"
            "以保持 DNS 重绑定防护。",
            file=sys.stderr,
        )
        return 2
    from kb_agent.config import load_settings
    from kb_agent.retrieval.runtime import RetrievalRuntime

    settings = load_settings(args.config)
    worker = RetrievalRuntime(settings, corpus="library")
    # Over stdio, stdout carries the protocol: model loading may print, so not there.
    with contextlib.redirect_stdout(sys.stderr):
        worker.start()
    try:
        server = build_server(lambda question, top_k: worker.search(question, top_k=top_k))
        if args.transport == "stdio":
            server.run("stdio")
        else:
            import uvicorn

            app = http_app(server, host=args.host, allowed_hosts=args.allowed_host)
            uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    finally:
        worker.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
