"""显式本地配置：命令行覆盖 TOML，再使用旧默认；不搜索环境文件或凭证。"""

import json
import os
import re
import tomllib
from pathlib import Path, PureWindowsPath
from typing import Literal, Self

from pydantic import Field, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic_settings.sources import InitSettingsSource

from kb_agent.model_assets import BGE_MODEL_DIR as BGE_MODEL_DIR
from kb_agent.model_assets import ROOT

LOOPBACK_HOST = "127.0.0.1"
DEFAULT_MODEL_ALIAS = "Qwen3-30B-A3B-Instruct-2507"
MAX_CONFIG_BYTES = 64 * 1024
PATH_FIELDS = (
    "data_dir",
    "bge_model_dir",
    "embedding_model_dir",
    "reranker_model_dir",
    "ocr_table_model",
    "eval_output_dir",
    "grpc_tls_cert_file",
    "grpc_tls_key_file",
    "grpc_import_root",
)
SCOPE_ID = r"^[A-Za-z0-9_-]{1,64}$"


class ConfigError(ValueError):
    """可显示的匿名配置错误，不携带路径或配置原值。"""


def local_path(value: str | Path, base: Path) -> Path:
    """只规范本机路径格式；不探测目录、展开环境变量或创建文件。"""
    if not isinstance(value, (str, Path)):
        raise ValueError("invalid path type")
    text = str(value)
    if (
        not text
        or not text.strip()
        or text.startswith("~")
        or any(ord(c) < 32 or c in '<>"|?*' for c in text)
    ):
        raise ValueError("invalid path")
    windows = PureWindowsPath(text)
    if os.name == "nt":
        if windows.drive and not re.fullmatch(r"[A-Za-z]:", windows.drive):
            raise ValueError("non-local path")
        if bool(windows.root) != bool(windows.drive):
            raise ValueError("ambiguous path")
    elif windows.drive or "\\" in text:
        # On POSIX a drive, UNC or backslash path would silently become a relative name.
        raise ValueError("non-local path")
    # Reserved device names and stream or trailing-dot components stay invalid on every
    # platform, so a configuration accepted on Linux also works on Windows.
    parts = windows.parts[1:] if windows.anchor else windows.parts
    if any(PureWindowsPath(part).is_reserved() for part in parts):
        raise ValueError("reserved Windows path")
    if any(":" in part or part.endswith((" ", ".")) and part not in {".", ".."} for part in parts):
        raise ValueError("invalid path component")
    path = Path(text)
    return Path(os.path.abspath(path if path.is_absolute() else base / path))


class LocalSettings(BaseSettings):
    model_config = SettingsConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        validate_default=True,
        env_file=None,
        secrets_dir=None,
        hide_input_in_errors=True,
    )

    data_dir: Path = ROOT / "data"
    bge_model_dir: Path = BGE_MODEL_DIR
    # bge_model_dir is retained for historical CLI experiments, never reinterpreted.
    retrieval_profile: Literal["legacy-small", "qwen-rerank-v1"] = "qwen-rerank-v1"
    embedding_model: Literal["bge-m3", "qwen3-embedding-0.6b"] = "bge-m3"
    embedding_model_dir: Path = ROOT / ".cache" / "models" / "bge-m3"
    reranker_model_dir: Path = ROOT / ".cache" / "models" / "Qwen3-Reranker-0.6B"
    rerank_enabled: bool = True
    # cpu or cuda (#75). The embedding device is part of the index fingerprint: switching
    # an existing library needs migrate. The reranker device leaves indexes valid.
    embedding_device: Literal["cpu", "cuda"] = "cpu"
    reranker_device: Literal["cpu", "cuda"] = "cpu"
    # local, or api (#1): vectors from an OpenAI-compatible embeddings endpoint (e.g. a hosted
    # BGE-M3, embedding_api_model), the key only from the environment variable
    # embedding_api_key_env. Chunking keeps the local tokenizer of embedding_model_dir, so
    # the chunks match the local backend's. Part of the index fingerprint (model and "api"
    # device): a library built one way is rebuilt to switch. Off until compared.
    embedding_backend: Literal["local", "api"] = "local"
    embedding_api_base_url: str = Field(default="", max_length=2048)
    embedding_api_model: str = Field(default="", max_length=128, pattern=r"^[A-Za-z0-9._/:-]*$")
    # The hosted model's vector size (BGE-M3 1024; Qwen3-Embedding-4B 2560, -8B 4096) and
    # its query convention: qwen3 prefixes every question with the Qwen3-Embedding
    # instruction, as the local qwen3-embedding-0.6b does; documents never get one. Both
    # are in the fingerprint; the defaults leave a BGE-M3 library's fingerprint unchanged.
    embedding_api_dimensions: int = Field(default=1024, ge=64, le=8192)
    embedding_api_query_prompt: Literal["none", "qwen3"] = "none"
    embedding_api_key_env: str = Field(
        default="KNOWTRACE_EMBEDDING_API_KEY", pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,127}$"
    )
    # Texts per request and requests in flight; a 429 or 5xx is retried twice.
    embedding_api_batch: int = Field(default=32, ge=1, le=64)
    embedding_api_concurrency: int = Field(default=4, ge=1, le=16)
    embedding_api_timeout_seconds: int = Field(default=60, ge=1, le=600)
    # local, or api (#98): reranking scores from a hosted rerank endpoint (POST {base}/rerank,
    # e.g. Qwen3-Reranker-0.6B served elsewhere), the key only from reranker_api_key_env.
    # Not part of the index fingerprint (the vectors are the same). Off until compared.
    reranker_backend: Literal["local", "api"] = "local"
    reranker_api_base_url: str = Field(default="", max_length=2048)
    reranker_api_model: str = Field(default="", max_length=128, pattern=r"^[A-Za-z0-9._/:-]*$")
    reranker_api_key_env: str = Field(
        default="KNOWTRACE_RERANK_API_KEY", pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,127}$"
    )
    reranker_api_timeout_seconds: int = Field(default=30, ge=1, le=600)
    # approximate: the vector store's HNSW graph search; exact (#78): cosine distance to
    # every stored vector, kept in memory from the open-time seal check. Not in the index
    # fingerprint: the vectors are the same, only the search over them differs. Exact by
    # default: on the frozen v1.4 set approximate search lost
    # 4 complete evidence sets and 5 recall@5 questions for 0.07 s per question.
    dense_search: Literal["approximate", "exact"] = "exact"
    # off, or rrf (#37): the dense path also takes BM25 hits from the library's keyword
    # index and fuses the two rankings by reciprocal rank before folding and reranking.
    # On by default: on the frozen v1.4 set it raised recall@5
    # from 87.4% to 94.8% (9 questions better, 0 worse) for about 1.5 s more per question.
    keyword_fusion: Literal["off", "rrf"] = "rrf"
    # as_typed, or library (#3): Latin words of the question take the library's most used
    # spelling (aiot -> AIoT) for retrieval and reranking; the answer sees the question as typed.
    # Library by default: on the v1.4 writing variants the six
    # questions that differ only in letter case hand over the same evidence (3 of 6 before).
    query_case: Literal["as_typed", "library"] = "library"
    # off, or companies (#38): a question naming two or more of the library's companies (by
    # name, stock code or abbreviation, read from the filings) is also searched once per
    # company; each company's best evidence is handed over in turn, the question's own after.
    # Off by default: judged answers
    # (v1.4, judge v3) did not improve, 5 of the 7 questions it acts on got worse. A question
    # naming three companies shares the five hand-off slots, and one company got only a segment
    # table (q58). To be turned on again once each company's slots are fixed.
    query_split: Literal["off", "companies"] = "off"
    # off, or llm (K4): the fixed flow first asks the model to rewrite the question into a
    # retrieval query (retrieval/rewrite.py); a rewrite that changes the question's companies
    # or years is discarded, the question's own candidates always stay, and the answer sees
    # the question. One extra model call per question; off until measured.
    query_rewrite: Literal["off", "llm"] = "off"
    # off, or on (#86): the agent may call a fixed calculator (同比, 占比, 差额, 合计) over
    # figures of texts it has read; inputs are checked against those texts.
    agent_calculator: Literal["off", "on"] = "off"
    # off, or on (#43): the agent may load instruction skills (SKILL.md under
    # kb_agent/skills, e.g. 财报口径) into its planning context; text only, never evidence.
    agent_skills: Literal["off", "on"] = "off"
    # off, or on (#41): the agent may list the library's filings through the catalog MCP
    # server (kb_agent mcp-catalog, started as a stdio subprocess); navigation only. On
    # declares the library public: file names and companies go to the planner's model.
    agent_mcp_catalog: Literal["off", "on"] = "off"
    # #112 (11-06): finish check, relation lookup, search filter, filing search and top-up are on
    # by default, with the larger planning allowance below: the agent measured on v1.5.
    # on, or off (#64): before an agent finishes as answer_ready, the years and library
    # companies the question names must appear in its selected texts; else the planner
    # gets one more round with what is missing, and a second such finish falls back.
    agent_finish_check: Literal["off", "on"] = "on"
    # on, or off (#92, #95): the agent may look up relations between companies and people
    # in the library's relation store (<data_dir>/graph/relations.sqlite, built by
    # scripts/build_graph.py for this corpus version); leads only, never evidence. Without a
    # store for the current corpus the tool is simply not offered.
    agent_relation_lookup: Literal["off", "on"] = "on"
    # The filter of the agent's own searches (#91 follow-up, 11-04), or off: a search query
    # naming library companies keeps to their filings, narrowed like retrieval_filter's value
    # of the same name. Off leaves agent searches unfiltered, as before (except #10).
    agent_search_filter: Literal["off", "company", "company_period", "company_period_type"] = (
        "company_period"
    )
    # on, or off (#91 follow-up, 11-04): the agent may search one company's filings one by
    # one (search_each_filing: the best pages of each filing of the years and kinds given), for
    # questions over several periods or reports.
    agent_filing_search: Literal["off", "on"] = "on"
    # on, or off (#91 follow-up, 11-04): after the agent finishes with texts, the fixed
    # retrieval's best positions are read into its selection too, up to five texts in all.
    agent_top_up: Literal["off", "on"] = "on"
    # off, or on (#91 follow-up, 11-04): a ready finish also lists the question's
    # sub-questions with the read texts behind each; one without texts sends the planner
    # back once (then the fixed fallback).
    agent_checklist: Literal["off", "on"] = "off"
    # mixed_roles (default, #112), or always (#91 follow-up): the supervisor splits only when the
    # plan asks two kinds of specialist, or as planned (workflows/multi_agent.SPLIT_POLICIES).
    multi_agent_split: Literal["always", "mixed_roles"] = "mixed_roles"
    # One agent question's planning allowance (#91 follow-up, 11-04): planning steps, and the
    # cumulative planning tokens (every planning call re-sends the question and history).
    # Sized for a cloud model (#112): at 8 and 12000, most agent fallbacks in the v1.5 run had spent
    # the token total by step 5 or 6. A small local model may need them lower.
    agent_max_steps: int = Field(default=10, ge=1, le=16)
    agent_planning_tokens: int = Field(default=40_000, ge=2_000, le=256 * 1024)
    # The planner's history (all observations) in bytes; reads are the bulk of it.
    agent_history_bytes: int = Field(default=64 * 1024, ge=4 * 1024, le=256 * 1024)
    # on (default), or off: questions asking for investment advice or price and return
    # forecasts are refused at the entry with QUESTION_OUT_OF_SCOPE, before retrieval or
    # any model call (qa/scope.py). Off only for diagnosing a false refusal.
    scope_guard: Literal["on", "off"] = "on"
    # 0 (off), or the tokens a conversation's history may take in a request (#42): over it,
    # the oldest recent turns keep only their questions, then earlier questions and the
    # oldest turns go; topic, constraints and the latest turn stay. Counted like requests.
    history_token_budget: int = Field(default=0, ge=0, le=16384)
    # off, company or company_period (#88): a query naming the library's companies searches
    # only their filings (company_period: only those of the years it names, half-year reports
    # when it asks about a half year; a period the library lacks keeps the company's filings).
    # company_period by default: with query_split it took the
    # v1.4 complete evidence sets from 60 to 62 of 66 (0 worse), and on a 54-filing library
    # (#85) from 56 to 62 of 66 (6 better, 0 worse, p = 0.031), the same as on 12 filings.
    # company_period_type (K4) also narrows to the report types the question names ("年报",
    # "半年度报告", "三季报"), with the same fallback; an option, measured against company_period.
    retrieval_filter: Literal["off", "company", "company_period", "company_period_type"] = (
        "company_period"
    )
    # K7.5 (#107): when a filing the question asks about was corrected, replaced or revised,
    # each text of it carries a version note for the model; questions about filings with no
    # such relation do not change. asked (the default since 11-08, #124): the newer filing's
    # best text also joins the hand-off, but only when the question asks a figure a notice's
    # table changed or the period of a report a replacement took over. on (the default from
    # 11-06 to 11-08): it joins for any question about such a filing, which cost v1.5
    # Recall@5 81.7 -> 79.0%. off: no notes and no slots.
    filing_versions: Literal["off", "on", "asked"] = "asked"
    # recursive-v1: 350-token chunks; parent-child-v1 (#35): 128-token children for search,
    # handed to the model as their parent block (whole record up to 1600 characters).
    chunking_profile: Literal["recursive-v1", "parent-child-v1"] = "recursive-v1"
    # off, or rapidocr (#34): PDF pages without a text layer are rendered and read by RapidOCR
    # on the CPU, which needs the ocr extra. On, the parser fingerprint gains the engine's
    # version, so a new import job parses its files again; off leaves the fingerprint as is.
    # auto (the default since 11-03, after the real-scan acceptance): rapidocr where the ocr
    # extra is installed at its pinned releases, off elsewhere (ingestion.ocr.resolve), so
    # the fingerprint follows what actually runs.
    ocr: Literal["off", "rapidocr", "auto"] = "auto"
    # ONNX Runtime and OpenCV threads for OCR; their default, a thread per core, would take
    # the CPU from embedding and the API. Not in the fingerprint: the count changes no result.
    ocr_threads: int = Field(default=2, ge=1, le=64)
    # Seconds each page OCR is about to read adds to the file's parse_timeout_seconds, so a
    # scanned file is not held to a text file's budget (a page takes about 4-5 s on 2 threads).
    # Stop requests and the timeout are checked before every such page. Not in the
    # fingerprint: it bounds how long a parse may run and changes no parsed text.
    ocr_page_timeout_seconds: int = Field(default=30, ge=5, le=600)
    # off, or rapidtable (#89): with OCR on, tables on the pages it reads are found by
    # RapidLayout and read into rows by RapidTable, and kept only when every row's name and
    # figures stand on one line of the image. Needs the ocr extra and ocr_table_model. On,
    # the parser fingerprint gains the table engine's version; off leaves it as is.
    ocr_tables: Literal["off", "rapidtable"] = "off"
    # off, or on (K7.5, #114): a PDF page with a large image goes to a vision model at import,
    # and a page with a data chart gains an unchecked text record of it. On, the parser
    # fingerprint gains the model, so a new import job parses its files again. Pages go to
    # the service, so use it on public filings only.
    chart_reading: Literal["off", "on"] = "off"
    chart_model: str = Field(default="zai-org/GLM-4.5V", min_length=1, max_length=128)
    chart_base_url: str = Field(default="https://api.siliconflow.cn/v1", min_length=8)
    chart_api_key_env: str = Field(
        default="KNOWTRACE_CHART_API_KEY", pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,127}$"
    )
    # The SLANet-plus model file RapidTable reads with, checked by SHA-256 when the engine
    # starts; never downloaded at run time. Not in the fingerprint: the hash is fixed.
    ocr_table_model: Path | None = None
    # off, or rapidtable (#89 step 2): on pages with a text layer, borderless tables
    # pdfplumber did not find are looked for by the same engines, read from the page's own
    # words, with the same row check. Needs the ocr extra and ocr_table_model (OCR itself
    # may stay off). On, the parser fingerprint gains its own suffix; off changes nothing.
    layout_tables: Literal["off", "rapidtable"] = "off"
    # Post-generation claim support check; off until the business baseline compares on and off.
    support_check: bool = False
    # 5, or 3: evidence IDs one answer claim may cite, with the prompt sentence for it
    # (grounded_answer.CITATION_RULES). 5 by default; 3 is the earlier
    # answer prompt, kept so the two can be compared in the same session.
    answer_evidence_limit: Literal[3, 5] = 5
    # #9 second layer: mark evidence written as orders to the model (instruction_marks.py);
    # off until the K5 milestone run compares it on the frozen injection questions.
    instruction_marks: Literal["off", "on"] = "off"
    # #23: OpenTelemetry spans of every question, content-free: "file" writes
    # <data_dir>/traces/spans.jsonl, "otlp" batches them to the collector at tracing_endpoint.
    tracing: Literal["off", "file", "otlp"] = "off"
    tracing_endpoint: str = Field(
        default="http://127.0.0.1:4317", pattern=r"^https?://[A-Za-z0-9.\-\[\]:]+$"
    )
    eval_output_dir: Path = ROOT / "output" / "retrieval-eval"
    parse_timeout_seconds: int = Field(default=120, ge=1, le=600)
    # Configuration may tighten the prototype's existing resource ceilings.
    max_file_bytes: int = Field(default=200 * 1024 * 1024, gt=0, le=200 * 1024 * 1024)
    max_office_uncompressed_bytes: int = Field(
        default=512 * 1024 * 1024, gt=0, le=512 * 1024 * 1024
    )
    api_port: int = Field(default=8765, ge=1, le=65535)
    # Every model requires an explicit compatible endpoint, including local servers.
    # "anthropic": Claude as a second judge through the official SDK
    # (optional judge extra); judge requests only, no base URL, effort low/medium/high.
    llm_provider: Literal["openai_compatible", "anthropic"] = "openai_compatible"
    # Label recorded with each model call (#22), e.g. "deepseek"; never the base URL.
    llm_provider_label: str | None = Field(default=None, pattern=r"^[a-z0-9][a-z0-9_.-]{0,63}$")
    llm_base_url: str | None = Field(default=None, min_length=1, max_length=2048)
    llm_auth: Literal["env", "none"] = "env"
    llm_api_key_env: str = Field(
        default="KNOWTRACE_LLM_API_KEY", pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,127}$"
    )
    network_api_key_env: str = Field(
        default="KNOWTRACE_LLM_API_KEY", pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,127}$"
    )
    llm_response_format: Literal["json_schema", "json_object"] = "json_schema"
    llm_action_mode: Literal["json_schema", "tools"] = "json_schema"
    llm_max_tokens_field: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    llm_send_seed: bool = False
    llm_thinking: Literal["enabled", "disabled"] | None = None
    # OpenAI's reasoning models (a #57 judge) accept only their default temperature: false
    # leaves temperature out of every request. Their effort goes out as reasoning_effort,
    # only when set and never together with llm_thinking (DeepSeek's switch).
    llm_send_temperature: bool = True
    llm_reasoning_effort: Literal["none", "minimal", "low", "medium", "high"] | None = None
    llm_input_counter: Literal["utf8_upper_bound", "deepseek_v41_1017"] = "utf8_upper_bound"
    model_alias: str = Field(
        default=DEFAULT_MODEL_ALIAS, pattern=r"^[A-Za-z0-9][A-Za-z0-9_./:-]{0,255}$"
    )
    context_tokens: int = Field(default=4096, gt=0)
    max_output_tokens: int = Field(default=1024, gt=0)
    repair_max_tokens: int = Field(default=512, gt=0)
    llm_timeout_seconds: int = Field(default=300, ge=1, le=600)
    # Engine gRPC service (#22): one workspace and one knowledge base per instance, a
    # Bearer service token read from the named environment variable, TLS unless loopback.
    grpc_host: str = Field(default=LOOPBACK_HOST, pattern=r"^[A-Za-z0-9.\-:\[\]]{1,253}$")
    grpc_port: int = Field(default=50051, ge=1, le=65535)
    grpc_max_workers: int = Field(default=8, ge=1, le=64)
    grpc_token_env: str = Field(
        default="KNOWTRACE_ENGINE_TOKEN", pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,127}$"
    )
    grpc_workspace_id: str | None = Field(default=None, pattern=SCOPE_ID)
    grpc_knowledge_base_id: str | None = Field(default=None, pattern=SCOPE_ID)
    grpc_tls_cert_file: Path | None = None
    grpc_tls_key_file: Path | None = None
    # Where ImportDocument.source_ref paths resolve (#22); without it only inline content works.
    grpc_import_root: Path | None = None
    # #96: stream EvidenceFound (where the answer will look) and ClaimChecked (each claim of
    # the validated answer). Off until the Server and its page understand them (Server PR
    # #92): older receivers reject unknown events. Turning it on changes no answer.
    grpc_checked_events: bool = False

    def __init__(self, **values):
        # In the pinned pydantic-settings 2.15, customising sources alone still
        # constructs environment/dotenv sources. Supply the explicit source directly.
        source = InitSettingsSource(type(self), init_kwargs=values)
        super().__init__(_build_sources=((source,), values))

    @classmethod
    def _settings_log_debug(cls, states) -> None:
        # PYDANTIC_SETTINGS_DEBUG must never enable logging of local configuration.
        return None

    @field_validator(*PATH_FIELDS, mode="before")
    @classmethod
    def validate_path(cls, value) -> Path:
        if value is None:
            return value
        return local_path(value, ROOT)

    @model_validator(mode="after")
    def validate_budgets(self) -> Self:
        if max(self.max_output_tokens, self.repair_max_tokens) >= self.context_tokens:
            raise ValueError("output budgets must be below context")
        if self.llm_thinking is not None and self.llm_reasoning_effort is not None:
            raise ValueError("llm_thinking and llm_reasoning_effort are exclusive")
        if self.llm_provider == "anthropic" and (
            self.llm_base_url is not None
            or self.llm_auth != "env"
            or self.llm_thinking is not None
            or self.llm_reasoning_effort not in ("low", "medium", "high")
        ):
            raise ValueError("anthropic needs llm_auth env, effort low/medium/high, no base URL")
        if self.ocr_tables != "off" and (self.ocr == "off" or self.ocr_table_model is None):
            raise ValueError("ocr_tables needs ocr and ocr_table_model")
        if self.layout_tables != "off" and self.ocr_table_model is None:
            raise ValueError("layout_tables needs ocr_table_model")
        return self


def settings_text(settings: LocalSettings) -> str:
    """Serialize every explicit setting; model/config directories need no writes."""
    rows = []
    for key, value in settings.model_dump().items():
        if value is not None:
            literal = (
                str(value).lower()
                if isinstance(value, (bool, int))
                else json.dumps(str(value), ensure_ascii=False)
            )
            rows.append(f"{key} = {literal}\n")
    return "".join(rows)


def load_settings(
    config_path: Path | None = None,
    *,
    parse_timeout_seconds: int | None = None,
) -> LocalSettings:
    values = {}
    if config_path is not None:
        try:
            path = local_path(config_path, Path.cwd())
            if path.suffix.casefold() != ".toml" or any(
                part.casefold() == ".env" or part.casefold().startswith(".env.")
                for part in path.parts
            ):
                raise ValueError
            if any(p.is_symlink() or p.is_junction() for p in (path, *path.parents)):
                raise ValueError
        except (ValueError, OSError):
            raise ConfigError("配置文件须为显式指定的本机 TOML 文件（CFG_PATH）") from None
        try:
            with path.open("rb") as source:
                raw = source.read(MAX_CONFIG_BYTES + 1)
            if len(raw) > MAX_CONFIG_BYTES:
                raise ValueError
            values = tomllib.loads(raw.decode("utf-8"))
            if "retrieval_profile" not in values:
                if any(
                    key in values
                    for key in ("embedding_model", "embedding_model_dir", "reranker_model_dir")
                ):
                    raise ValueError
                values["retrieval_profile"] = "legacy-small"
            for name in PATH_FIELDS:
                if name in values:
                    values[name] = local_path(values[name], path.parent)
        except (OSError, ValueError, UnicodeError):
            raise ConfigError("无法读取配置或配置格式无效（CFG_READ）") from None
    for name, value in (("parse_timeout_seconds", parse_timeout_seconds),):
        if value is not None:
            values[name] = value
    try:
        return LocalSettings(**values)
    except (ValidationError, ValueError, TypeError):
        raise ConfigError("本地配置的字段、路径、端口或预算无效（CFG_INVALID）") from None
