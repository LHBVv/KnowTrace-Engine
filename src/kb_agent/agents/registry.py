"""#92: every agent tool declared once, and the optional tools one request may use.

A declaration names the tool, how the page shows it, whether it is a local or a network
action (or a program check shown in the process), the settings switch that offers it
(None: always offered) and, for a navigation-only data tool, the result fields the
process view keeps. The tool lists elsewhere (the task stage whitelist, the planning and
handle projections, the process view) are derived from here; the bespoke projections of
the base tools (search, outline, read, finish, web) stay where they are.

A provided tool (step 2) is a data tool declared whole here: its arguments model, the
sentence the planner gets while it is on, and a provider made per tool session from the
settings and corpus (None when it cannot serve that corpus, and then it is not offered).
The action union, the session's dispatch and the planner prompt take it from here, so a
new tool of this kind is its declaration, its module and a page renderer.

A ``ToolProfile`` is the set of optional tools one request may use; the base tools are
always on. Without one a request uses the settings, byte for byte as before. A profile
derived for a sub-request may only narrow its parent (a mandate never widens), and the
run records which profile it used and what it was narrowed from.
"""

import hashlib
import importlib
import json
from dataclasses import dataclass


@dataclass(frozen=True)
class ToolSpec:
    name: str
    label: str
    scope: str  # "local", "network" or "check"
    option: str | None = None
    data: str = ""  # process-view fields of a navigation-only data tool
    # A provided tool: "module:attribute" of its arguments model and of its provider
    # factory provider(settings, corpus_id) -> callable(arguments) -> data | None.
    arguments: str = ""
    provider: str = ""
    prompt: str = ""  # added to the planner prompt while the tool is on


def load(path):
    module, _, attribute = path.partition(":")
    return getattr(importlib.import_module(module), attribute)


# #95: the relation store's lookup; relations are leads, the agent still reads the source.
RELATION_PROMPT = """relation_lookup查公司与公司、公司与人的关系（子公司、股东、董事监事与高管、控股股东与实际控制人、关联交易、收购），name填公司或人名，hops为1（默认，按类别列出）或2（再看相连实体的关系）。结果只是线索，不是证据，不能选入finish；出处带ref_id的，直接read_context读这一处原文核实，没有ref_id的先用引句或公司名keyword_search。
"""


SPECS = (
    ToolSpec("keyword_search", "查找问题文本", "local"),
    ToolSpec("vector_search", "查找相关内容", "local"),
    ToolSpec("document_outline", "查看资料目录", "local"),
    ToolSpec("read_context", "阅读上下文", "local"),
    # #91 follow-up: one company's filings searched one by one; returns locators like a search.
    ToolSpec("search_each_filing", "逐份公告查找", "local", "agent_filing_search"),
    ToolSpec("calculate", "按原文推算", "local", "agent_calculator", "calculation refused"),
    ToolSpec("load_skill", "读取做法说明", "local", "agent_skills", "skill"),
    ToolSpec(
        "list_filings",
        "查看资料目录（MCP）",
        "local",
        "agent_mcp_catalog",
        "available error_code filings total truncated",
    ),
    ToolSpec(
        "relation_lookup",
        "查询公司关系",
        "local",
        "agent_relation_lookup",
        "name sections relations refused clue_only truncated shown total",
        arguments="kb_agent.graph.tool:RelationArguments",
        provider="kb_agent.graph.tool:provider",
        prompt=RELATION_PROMPT,
    ),
    ToolSpec("finish", "完成选证", "local"),
    ToolSpec("web_search", "搜索公开问题", "network"),
    ToolSpec("fetch_page", "阅读网页快照", "network"),
    ToolSpec("review_web", "AI 核对一条线索", "network"),
    # #64: not a model action; the program's answer to a finish that missed a year or company.
    ToolSpec("finish_check", "收尾核对", "check", "agent_finish_check"),
)
BY_NAME = {spec.name: spec for spec in SPECS}
# Tools a model may call, local and network, in declaration order.
ACTIONS = tuple(spec.name for spec in SPECS if spec.scope != "check")
# Results with no handles of their own, kept whole for the planner (calculate names only
# contexts already read; its inputs are expanded like finish's).
DATA_TOOLS = frozenset(spec.name for spec in SPECS if spec.data or spec.scope == "check")
# The optional tools a profile chooses from, in the order their actions join the schema.
OPTIONAL = tuple(spec.name for spec in SPECS if spec.option)
# Tools declared whole here (step 2), in the same order.
PROVIDED = tuple(spec.name for spec in SPECS if spec.provider)


class ToolProfileError(ValueError):
    CODES = {"TOOL_PROFILE_INVALID", "TOOL_PROFILE_WIDENED"}

    def __init__(self, code):
        if code not in self.CODES:
            raise ValueError("Unknown tool profile error")
        self.code = code
        super().__init__(code)


@dataclass(frozen=True)
class ToolProfile:
    enabled: frozenset
    parent: str | None = None  # the digest of the profile this one was narrowed from
    # K7.5 (#110): the document types this profile may search; None is every type.
    documents: frozenset | None = None

    def __post_init__(self):
        if (
            type(self.enabled) is not frozenset
            or self.documents is not None
            and type(self.documents) is not frozenset
            or any(type(name) is not str or name not in OPTIONAL for name in self.enabled)
            or self.parent is not None
            and (type(self.parent) is not str or len(self.parent) != 16)
        ):
            raise ToolProfileError("TOOL_PROFILE_INVALID")

    @classmethod
    def of(cls, names=()):
        """A request-level profile: these optional tools on, whatever the settings say."""
        if isinstance(names, (str, bytes)):
            raise ToolProfileError("TOOL_PROFILE_INVALID")
        try:
            return cls(frozenset(names))
        except TypeError:
            raise ToolProfileError("TOOL_PROFILE_INVALID") from None

    @classmethod
    def from_settings(cls, settings):
        return cls(
            frozenset(
                spec.name
                for spec in SPECS
                if spec.option and getattr(settings, spec.option, "off") == "on"
            )
        )

    def narrow(self, names, documents=None):
        """A sub-request's profile: a subset of this one, or TOOL_PROFILE_WIDENED."""
        child = ToolProfile.of(names)
        if not child.enabled <= self.enabled:
            raise ToolProfileError("TOOL_PROFILE_WIDENED")
        if self.documents is not None and (documents is None or not documents <= self.documents):
            raise ToolProfileError("TOOL_PROFILE_WIDENED")
        return ToolProfile(child.enabled, parent=self.digest, documents=documents)

    def __contains__(self, name):
        return name in self.enabled

    @property
    def digest(self):
        encoded = json.dumps(
            dict(
                enabled=sorted(self.enabled),
                parent=self.parent,
                **({} if self.documents is None else {"documents": sorted(self.documents)}),
            ),
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]

    def record(self):
        return dict(
            enabled=[name for name in OPTIONAL if name in self.enabled],
            digest=self.digest,
            **({"parent": self.parent} if self.parent is not None else {}),
            **({} if self.documents is None else {"documents": sorted(self.documents)}),
        )
