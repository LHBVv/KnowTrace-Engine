"""本地检索 demo：自编样例或显式文件 → 本地 BGE → 内存 Chroma → 片段及出处。

不读取 .env，不启动服务器，不持久化正文或向量。退出后重建索引。
单人开发演示，不提供企业身份认证或多用户权限。
"""

import hashlib
import importlib
import os
import sys
import time
import uuid
from contextlib import redirect_stdout
from pathlib import Path

from kb_agent.config import BGE_MODEL_DIR, ROOT, ConfigError, LocalSettings, load_settings
from kb_agent.ingestion.load_documents import load_file, read_header_config
from kb_agent.observability.anonymous_log import LogArgumentParser, RunLog, run_isolated_cli
from kb_agent.retrieval.retrieval_queries import RetrievalQueryError

MODEL_DIR = BGE_MODEL_DIR  # Default alias retained for existing evaluation callers.
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："


class DemoError(ValueError):
    """可以在终端显示、不包含第三方原始异常的诊断。"""


class QueryTooLongError(DemoError):
    """A valid question exceeding BGE's token capacity, not a worker crash."""


def configure_offline(cache_dir: Path | None = None) -> Path:
    """Retain the cache-path helper without changing the shared process.

    Model loaders enforce local-only reads through their explicit arguments.
    Retrieval must leave environment, networking, and working directory intact.
    """
    return cache_dir if cache_dir is not None else ROOT / ".cache" / "huggingface"


def local_chroma_module():
    """Reject implicit dotenv loading before the SDK's first import.

    Chroma creates its own default Settings during import. Client settings below
    disable dotenv separately; this check does not change cwd or read the file.
    """
    if "chromadb" not in sys.modules:
        try:
            os.lstat(Path.cwd() / ".env")
        except FileNotFoundError:
            pass
        except OSError:
            raise DemoError("CHROMA_CONFIGURATION_INVALID") from None
        else:
            raise DemoError("CHROMA_CONFIGURATION_INVALID")
    return importlib.import_module("chromadb")


def sample_records() -> list[dict]:
    samples = [
        (
            "虚构案例-交付改善",
            "交付延期分析应记录承诺交期、实际出货日期、物料齐套时间和延期原因。"
            "虚构项目采用每周延期清单，区分缺料、排产和客户变更，不把所有延期归因于产能。",
        ),
        (
            "虚构案例-库存治理",
            "库存积压分析应收集物料编码、库存数量、库龄、近期需求和采购在途。"
            "虚构项目将连续六个月没有领用的物料列为呆滞候选，由业务人员核实后处理。",
        ),
        (
            "自编模板-访谈提纲",
            "访谈记录应包括访谈对象职责、当前业务流程、问题实例及可核验依据。"
            "对于缺少证据的判断，登记待补数据与负责人，不直接作为报告结论。",
        ),
        (
            "自编说明-准时交付率",
            "本虚构示例的准时交付率等于按承诺日期完成交付的订单数除以"
            "当期应交付订单数。分子和分母使用同一统计期间，取消订单单独说明。",
        ),
        (
            "自编制度-差旅报销",
            "员工提交差旅报销时需提供交通票据、住宿发票和出差审批记录。"
            "报销由部门负责人审核后交财务处理。此内容完全自编，仅用于检索对照。",
        ),
        (
            "自编制度-设备维修",
            "设备故障工单记录故障发生时间、设备编号、现象、维修人员及"
            "处理结果。维修完成后记录恢复生产时间，用于统计停机损失。",
        ),
        (
            "自编模板-周度例会",
            "周度例会检查上周行动项、负责人、计划完成日与阻塞原因。"
            "本周新任务需明确预期成果，尚未完成的任务保留跟踪记录。",
        ),
    ]
    return [
        {
            "text": text,
            "source": title,
            "source_id": f"sample-{i}",
            "source_path": "内置自编样例",
            "location": "第 1 段",
        }
        for i, (title, text) in enumerate(samples)
    ]


def make_chunks(
    records: list[dict], tokenizer, max_tokens: int, *, profile: str = "recursive-v1"
) -> list[dict]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    def length(text):
        return len(tokenizer.encode(text, add_special_tokens=False, verbose=False))

    if profile == "parent-child-v1":
        return _parent_child_chunks(records, tokenizer, max_tokens, length)
    if profile != "recursive-v1":
        raise DemoError("未知的切块方式")
    chunks = []
    for record in records:
        context = record.get("context_prefix", "")
        body = record["text"]
        if context:
            if not body.startswith(context):
                raise DemoError("表格上下文与正文不一致")
            body = body[len(context) :]
        budget = min(350, max_tokens - 2) - length(context)
        if budget < 32:
            raise DemoError("表格上下文过长，请缩小表头配置或表格范围")
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=budget,
            chunk_overlap=min(50, budget // 4),
            length_function=length,
            separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
            keep_separator="end",
        )
        for ordinal, part in enumerate(splitter.split_text(body), start=1):
            text = context + part
            if len(tokenizer.encode(text, add_special_tokens=True, verbose=False)) > max_tokens:
                raise DemoError("片段超出模型 token 上限，停止入库以避免静默截断")
            meta = {k: v for k, v in record.items() if k not in {"text", "context_prefix"}}
            meta["chunk"] = ordinal
            key = f"{record['source_id']}\0{record['location']}\0{ordinal}\0{text}"
            chunks.append(
                {"id": hashlib.sha256(key.encode()).hexdigest(), "text": text, "metadata": meta}
            )
    if not chunks:
        raise DemoError("没有可索引的正文；扫描件需另行 OCR")
    return chunks


def _parent_child_chunks(records, tokenizer, max_tokens, length):
    """Children of at most 128 tokens cut inside parent blocks; see retrieval/parent_child."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    from kb_agent.retrieval import parent_child
    from kb_agent.retrieval.retrieval_queries import WHOLE_RECORD_CHARACTERS

    chunks = []
    for record in records:
        context = record.get("context_prefix", "")
        if context and not record["text"].startswith(context):
            raise DemoError("表格上下文与正文不一致")
        body = record["text"][len(context) :]
        # A long table prefix still leaves each child a readable piece of its row.
        budget = max(parent_child.CHILD_TOKENS - length(context), parent_child.MIN_BODY_TOKENS)
        if length(context) + budget > max_tokens - 2:
            raise DemoError("表格上下文过长，请缩小表头配置或表格范围")
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=budget,
            chunk_overlap=min(parent_child.CHILD_OVERLAP, budget // 4),
            length_function=length,
            separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
            keep_separator="end",
        )
        meta = {k: v for k, v in record.items() if k not in {"text", "context_prefix"}}
        for parent, (start, end) in enumerate(
            parent_child.record_parents(record, WHOLE_RECORD_CHARACTERS), start=1
        ):
            pieces = [piece for piece in splitter.split_text(body[start:end]) if piece.strip()]
            if len(pieces) >= parent_child.ORDINAL_STRIDE:
                raise DemoError("父块切出的子块过多")
            for child, piece in enumerate(pieces, start=1):
                text = context + piece
                if len(tokenizer.encode(text, add_special_tokens=True, verbose=False)) > max_tokens:
                    raise DemoError("片段超出模型 token 上限，停止入库以避免静默截断")
                ordinal = parent * parent_child.ORDINAL_STRIDE + child
                key = f"{record['source_id']}\0{record['location']}\0{ordinal}\0{text}"
                chunks.append(
                    {
                        "id": hashlib.sha256(key.encode()).hexdigest(),
                        "text": text,
                        "metadata": dict(meta, chunk=ordinal),
                    }
                )
    if not chunks:
        raise DemoError("没有可索引的正文；扫描件需另行 OCR")
    return chunks


def load_embedding(settings: LocalSettings | None = None):
    """Load only the explicitly configured local model, with no import-time effects."""
    settings = settings or load_settings()
    if not (settings.bge_model_dir / "model.safetensors").is_file():
        raise DemoError("缺少本地BGE模型；请核对配置目录或公开模型部署。")
    configure_offline(settings.data_dir / ".cache" / "huggingface")
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        str(settings.bge_model_dir),
        device="cpu",
        local_files_only=True,
        trust_remote_code=False,
        token=False,
    )


class LocalIndex:
    def __init__(
        self,
        records: list[dict],
        *,
        settings: LocalSettings | None = None,
        model=None,
        query_prefix=QUERY_PREFIX,
    ):
        self.model = model if model is not None else load_embedding(settings)
        self.query_prefix = query_prefix
        chromadb = local_chroma_module()
        from chromadb.config import Settings

        self.chunks = make_chunks(records, self.model.tokenizer, self.model.max_seq_length)
        self.client = chromadb.EphemeralClient(
            Settings(
                _env_file=None,
                anonymized_telemetry=False,
                allow_reset=False,
                chroma_api_impl="chromadb.api.rust.RustBindingsAPI",
            )
        )
        self.collection = self.client.create_collection(
            name=f"local-demo-{uuid.uuid4().hex}",
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
        )
        try:
            for start in range(0, len(self.chunks), 32):
                batch = self.chunks[start : start + 32]
                texts = [chunk["text"] for chunk in batch]
                vectors = self.model.encode(
                    texts, batch_size=8, normalize_embeddings=True, show_progress_bar=False
                )
                self.collection.add(
                    ids=[c["id"] for c in batch],
                    documents=texts,
                    metadatas=[c["metadata"] for c in batch],
                    embeddings=vectors.tolist(),
                )
        except BaseException:
            # The constructor has not returned an owned index to its caller yet.
            self.close()
            raise

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        query = query.strip()
        if not query:
            raise DemoError("请输入问题")
        if top_k < 1:
            raise DemoError("top-k 必须大于 0")
        prompted = self.query_prefix + query
        if (
            len(self.model.tokenizer.encode(prompted, add_special_tokens=True, verbose=False))
            > self.model.max_seq_length
        ):
            raise QueryTooLongError("问题加检索指令后超过模型上限，请缩短问题")
        vector = self.model.encode([prompted], normalize_embeddings=True, show_progress_bar=False)
        result = self.collection.query(
            query_embeddings=vector.tolist(),
            n_results=min(top_k, len(self.chunks)),
            include=["documents", "metadatas", "distances"],
        )
        return [
            {"text": text, "metadata": meta, "distance": float(distance)}
            for text, meta, distance in zip(
                result["documents"][0], result["metadatas"][0], result["distances"][0], strict=True
            )
        ]

    def close(self):
        self.client.delete_collection(self.collection.name)


def display_results(results: list[dict], *, stream=None) -> None:
    print("\n以下是相似片段，并非生成的答案；距离越小越相似，不代表答案置信度。", file=stream)
    for rank, item in enumerate(results, start=1):
        meta = item["metadata"]
        print(
            f"\n{rank}. {meta['source']} | {meta['location']} | 片段 {meta['chunk']}"
            f" | cosine distance={item['distance']:.4f}",
            file=stream,
        )
        print(item["text"], file=stream)
        print(f"来源：{meta['source_path']}", file=stream)


def main(*, diagnostic_stream=None, protocol_stream=None) -> int:
    log = RunLog("demo", stream=diagnostic_stream)
    parser = LogArgumentParser(log=log, description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--sample", action="store_true", help="只使用内置自编资料")
    inputs.add_argument("--files", type=Path, nargs="+", help="显式选择本地文件，不扫描目录")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--query", help="检索一次并退出；原文片段会显示在终端")
    mode.add_argument("--summary-only", action="store_true", help="验证解析与建索引，只输出统计")
    parser.add_argument("--config", type=Path, help="显式本机 TOML；BGE目录和解析上限")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--multi-query", action="store_true", help="按问号/分号拆分最多3个子问，融合检索结果"
    )
    parser.add_argument("--xlsx-headers", type=Path, help="单个 XLSX 的本机 JSON 表头行配置")
    with redirect_stdout(protocol_stream if protocol_stream is not None else sys.stdout):
        args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    if args.xlsx_headers and (
        not args.files or len(args.files) != 1 or args.files[0].suffix.lower() != ".xlsx"
    ):
        parser.error("--xlsx-headers requires one XLSX file")
    try:
        with log.step("run"):
            with log.step("config"):
                settings = load_settings(args.config)
            configure_offline()
            headers = None
            if args.xlsx_headers:
                with log.step("headers"):
                    headers = read_header_config(args.xlsx_headers, settings=settings)
            with log.step("parse") as metrics:
                records = sample_records() if args.sample else []
                if args.files:
                    for path in dict.fromkeys(args.files):
                        result = load_file(path, xlsx_header_rows=headers, settings=settings)
                        if not result.records:
                            raise DemoError("没有可提取正文，已停止，未跳过该文件")
                        records.extend(result.records)
                        print(
                            f"{path.name}：{len(result.records)}/{result.total_units} 个位置有文本。{result.note}",
                            file=protocol_stream,
                            flush=True,
                        )
                metrics.count = len(records)
            print(
                f"准备索引 {len(records)} 个原文位置；仅本机处理，退出后不保留索引。",
                file=protocol_stream,
                flush=True,
            )
            index = None
            try:
                with log.step("index") as metrics:
                    started = time.perf_counter()
                    index = LocalIndex(records, settings=settings)
                    metrics.count = len(index.chunks)
                print(
                    f"索引完成：{len(index.chunks)} 个片段，模型加载及建库 {time.perf_counter() - started:.2f} 秒。",
                    file=protocol_stream,
                    flush=True,
                )

                def search_and_display(query):
                    with log.step("search") as metrics:
                        if args.multi_query:
                            from kb_agent.retrieval.retrieval_queries import retrieve_multi

                            results = retrieve_multi(index, query, args.top_k)["results"]
                        else:
                            results = index.search(query, args.top_k)
                        metrics.count = len(results)
                    with log.step("display"):
                        if args.multi_query:
                            print(
                                "按完整问题与子问融合排序；下方距离只对应召回该片段的一路查询。",
                                file=protocol_stream,
                            )
                        display_results(results, stream=protocol_stream)

                if args.summary_only:
                    return 0
                if args.query:
                    search_and_display(args.query)
                    return 0
                print(
                    "输入问题检索；输入 /quit 退出。结果会在当前终端展示原文。",
                    file=protocol_stream,
                )
                while True:
                    print("\n问题> ", end="", file=protocol_stream, flush=True)
                    try:
                        query = input().strip()
                    except EOFError:
                        break
                    if query == "/quit":
                        break
                    try:
                        search_and_display(query)
                    except (DemoError, RetrievalQueryError) as exc:
                        print(exc, file=protocol_stream)
                return 0
            finally:
                if index is not None:
                    with log.step("cleanup"):
                        index.close()
    except ConfigError:
        raise SystemExit(2) from None
    except (EOFError, KeyboardInterrupt):
        return 0  # Keep this prototype's existing interactive exit convention.
    except Exception:
        return 1


if __name__ == "__main__":
    raise SystemExit(run_isolated_cli(main, "demo"))
