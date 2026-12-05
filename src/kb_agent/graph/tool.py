"""#95: the relation lookup as an agent tool, registered by #92 (``agents/registry.py``).

Read-only: it answers from the relation store and gives each relation's source
(document, company, location, quote) as data, never as evidence the answer may cite; the
agent still reads the cited text through its own read tool before it can use a fact.
The agent's provider opens the library's store (``<data_dir>/graph/relations.sqlite``)
for each call; the agent's session turns each source into a locator it can read and
drops the document identifier, which is not a planner handle (#91 follow-up).
"""

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from kb_agent.graph.store import GraphError, GraphStore, profile

NAME = "relation_lookup"
DESCRIPTION = (
    "查公司之间与公司和人之间的关系（子公司、股东、董事监事与高管、控股股东与实际控制人、"
    "关联交易、收购），每条附公告出处；结果只是线索，回答前要读出处原文。"
)
ARGUMENTS = {
    "type": "object",
    "additionalProperties": False,
    "required": ["name"],
    "properties": {
        "name": {"type": "string", "minLength": 1, "maxLength": 80},
        "hops": {"type": "integer", "enum": [1, 2]},
    },
}
MAX_RELATIONS = 30


@dataclass(frozen=True)
class ToolDeclaration:
    name: str
    description: str
    arguments: dict
    read_only: bool
    handles: bool
    execute: object


def lookup(store, arguments):
    """The observation for one call: relations grouped by kind, or a refusal code."""
    if (
        type(arguments) is not dict
        or set(arguments) - {"name", "hops"}
        or type(arguments.get("name")) is not str
        # type() first: True == 1 in Python, so a boolean would pass a value check.
        or type(arguments.get("hops", 1)) is not int
        or arguments.get("hops", 1) not in (1, 2)
    ):
        return dict(refused="GRAPH_QUERY_INVALID")
    try:
        if arguments.get("hops", 1) == 2:
            relations = store.relations_of(arguments["name"], hops=2, limit=MAX_RELATIONS)
            return dict(name=arguments["name"].strip(), relations=relations, clue_only=True)
        summary: dict = profile(store, arguments["name"])
    except GraphError as exc:
        return dict(refused=exc.code)
    shown, sections = 0, []
    for section in summary["sections"]:
        room = MAX_RELATIONS - shown
        if room <= 0:
            break
        sections.append(dict(section, relations=section["relations"][:room]))
        shown += len(sections[-1]["relations"])
    return dict(name=summary["name"], sections=sections, clue_only=True)


class RelationArguments(BaseModel):
    """The agent action's arguments; strict, so a boolean hops is refused."""

    model_config = ConfigDict(extra="forbid", strict=True)
    name: str = Field(min_length=1, max_length=80, pattern=r"\S")
    hops: int = Field(default=1, ge=1, le=2)


def store_path(settings):
    return Path(settings.data_dir) / "graph" / "relations.sqlite"


# The agent-facing result stays well under the tool session's 16 KiB per result: real
# companies' profiles reached 30 relations with three quoted sources each and failed the
# whole step with TOOL_RESULT_TOO_LARGE (11/02 check). A quarter of the agent's default
# 24 KiB history, so a lookup plus a search and a few reads still fit (11/02 review).
RESULT_BUDGET = 6 * 1024
SHORT_QUOTE = 60


def _size(value):
    return len(json.dumps(value, ensure_ascii=False).encode("utf-8"))


def _brief(relation):
    """One source per relation and a short quote: enough to search for the original."""
    relation = dict(relation)
    if "sources" in relation:
        relation["sources"] = [
            dict(source, quote=source["quote"][:SHORT_QUOTE]) for source in relation["sources"][:1]
        ]
    if "source" in relation:
        relation["source"] = dict(
            relation["source"], quote=relation["source"]["quote"][:SHORT_QUOTE]
        )
    return relation


def fit(data, budget=RESULT_BUDGET):
    """The result within ``budget`` bytes: first shorter sources, then fewer relations
    (from the end), with ``truncated`` and the counts shown and found."""
    if _size(data) <= budget or "refused" in data:
        return data
    if "relations" in data:
        groups, total = [dict(relations=data["relations"])], len(data["relations"])
    else:
        groups = [dict(section) for section in data["sections"]]
        total = sum(len(section["relations"]) for section in groups)
    for group in groups:
        group["relations"] = [_brief(relation) for relation in group["relations"]]

    def assemble():
        shown = sum(len(group["relations"]) for group in groups)
        body = (
            dict(data, relations=groups[0]["relations"])
            if "relations" in data
            else dict(data, sections=[group for group in groups if group["relations"]])
        )
        return dict(body, truncated=True, shown=shown, total=total)

    result = assemble()
    while _size(result) > budget and any(group["relations"] for group in groups):
        last = next(group for group in reversed(groups) if group["relations"])
        last["relations"] = last["relations"][:-1]
        result = assemble()
    return result


def provider(settings, corpus_id):
    """The agent's lookup for this library and corpus, or None when there is no store
    for them (none built, or built for another corpus version or extractor)."""
    path = store_path(settings)
    if not path.is_file():
        return None
    try:
        GraphStore(path, corpus_id, read_only=True).close()
    except (GraphError, sqlite3.Error, OSError):
        return None

    def call(arguments):
        # Opened per call: a lookup is rare and SQLite opens in about a millisecond, so
        # no connection outlives the call or crosses threads.
        if not path.is_file():
            return dict(refused="GRAPH_UNAVAILABLE")
        try:
            with GraphStore(path, corpus_id, read_only=True) as store:
                # Document identifiers stay for the agent's session, which turns each
                # source into a locator and drops them (#91 follow-up); never planner text.
                return fit(lookup(store, arguments))
        except GraphError as exc:
            return dict(refused=exc.code)
        except (sqlite3.Error, OSError):
            return dict(refused="GRAPH_UNAVAILABLE")

    return call


def declaration(store):
    return ToolDeclaration(
        name=NAME,
        description=DESCRIPTION,
        arguments=ARGUMENTS,
        read_only=True,
        handles=False,
        execute=lambda arguments: lookup(store, arguments),
    )
