"""Display-only remote leads from the accepted tool audit, never answer evidence."""

import re
from urllib.parse import urlsplit

from kb_agent.network.control import WebError
from kb_agent.network.http import checked_url
from kb_agent.network.leads import validate_clues


def _source(value):
    if type(value) is not dict or type(value.get("title")) is not str:
        raise ValueError
    title, url = value["title"], value["url"]
    host = urlsplit(url).hostname
    if len(title) > 1024 or checked_url(url, (host,)).url != url:
        raise ValueError
    return dict(title=title, url=url), host


def project_findings(steps):
    """Keep same-query links and review state separate from formal citations.

    Callers must audit live observations or verify the immutable process receipt
    first. Source URLs are syntax checked here; this never grants fetch access.
    """
    try:
        if type(steps) is not list or len(steps) > 16:
            raise ValueError
        searches, supported, unsupported = [], set(), set()
        queries = []
        blocked, seen = [], set()
        for step in steps:
            tool = step["action"]["tool"]
            data = step.get("result", {}).get("data", {})
            if tool == "web_search" and "query" in data:
                query_id = step["action"]["arguments"]["query_id"]
                query = data["query"]
                if (
                    query_id not in {"Q1", "Q2"}
                    or type(query) is not str
                    or not 0 < len(query) <= 256
                    or any(row["query_id"] == query_id for row in queries)
                ):
                    raise ValueError
                queries.append(dict(query_id=query_id, query=query))
            if tool == "web_search" and "hits" in data:
                query = step["action"]["arguments"]["query_id"]
                links = []
                hits, denied = data["hits"], data.get("blocked_sources", [])
                if (
                    type(hits) is not list
                    or type(denied) is not list
                    or max(len(hits), len(denied)) > 5
                ):
                    raise ValueError
                for item in hits + denied:
                    source, host = _source(item)
                    if source not in links:
                        links.append(source)
                    if item in denied and source["url"] not in seen:
                        if item["host"] != host:
                            raise ValueError
                        seen.add(source["url"])
                        blocked.append(dict(host=host, **source))
                clues = data.get("unverified_clues", [])
                validate_clues(tuple(clue["text"] for clue in clues))
                for clue in clues:
                    if not re.fullmatch(
                        r"H[0-9a-f]{32}_" + query + r"_[1-9][0-9]?", clue["clue_id"]
                    ):
                        raise ValueError
                    searches.append((clue, links))
            elif tool == "review_web":
                if data.get("verdict") == "supported" and "context" in data:
                    supported.add(data["clue_id"])
                elif data.get("verdict") == "unsupported":
                    unsupported.add(data["clue_id"])
        summary = [
            dict(
                clue_id=clue["clue_id"],
                text=clue["text"],
                sources=links,
                reason="WEB_REVIEW_UNSUPPORTED"
                if clue["clue_id"] in unsupported
                else "WEB_REVIEW_INCOMPLETE",
            )
            for clue, links in searches
            if clue["clue_id"] not in supported
        ]
        if len(summary) > 32 or len(blocked) > 10:
            raise ValueError
        return dict(network_summary=summary, blocked_sources=blocked, network_queries=queries)
    except Exception:
        raise WebError("WEB_WORKER_FAILED") from None
