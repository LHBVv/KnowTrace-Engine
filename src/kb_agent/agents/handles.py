"""Short model handles; canonical identities remain in the read-only tool protocol."""

from copy import deepcopy

from kb_agent.agents.registry import DATA_TOOLS

PREFIXES = {"doc_id": "D", "ref_id": "L", "context_id": "C", "result_id": "W", "clue_id": "H"}
FIELDS = {
    **{key: key for key in PREFIXES},
    "preview_ref_id": "ref_id",
    "preview_context_id": "context_id",
    "text_context_id": "context_id",
}


def handle_schema(schema):
    """Change only model-facing handle patterns, never the read-only tool schema."""
    result = deepcopy(schema)

    def visit(value):
        if isinstance(value, dict):
            props = value.get("properties", {})
            for key, prefix in PREFIXES.items():
                if key in props:
                    props[key]["pattern"] = rf"^{prefix}[1-9][0-9]{{0,3}}$"
            if "context_ids" in props:
                props["context_ids"]["items"]["pattern"] = r"^C[1-9][0-9]{0,3}$"
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(result)
    return result


def _nested_refs(value):
    """Every ref_id inside a data tool's result, in order."""
    if isinstance(value, list):
        return [ref for item in value for ref in _nested_refs(item)]
    if isinstance(value, dict):
        own = [value["ref_id"]] if type(value.get("ref_id")) is str else []
        return own + [ref for k, v in value.items() if k != "ref_id" for ref in _nested_refs(v)]
    return []


class PlannerHandles:
    """Deterministically rebuild from successful observations in append order.

    Each phase uses the complete history, even if finish projects reads only.
    No instance is shared across requests. Only protocol fields are mapped;
    query, source, location, prefixes and document text remain opaque strings.
    """

    def __init__(self, observations):
        self.forward = {key: {} for key in PREFIXES}
        self.reverse = {key: {} for key in PREFIXES}
        for observation in observations:
            tool, data = observation["action"]["tool"], observation["result"]["data"]
            if tool in {
                "keyword_search",
                "vector_search",
                "search_each_filing",
                "document_outline",
            }:
                rows = data["positions" if tool == "document_outline" else "hits"]
                fields = ("doc_id", "ref_id")
            elif tool == "read_context":
                rows, fields = [data["context"]], ("doc_id", "context_id")
            elif tool == "web_search":
                rows, fields = data.get("hits", []), ("result_id",)
                for clue in data.get("unverified_clues", []):
                    real = clue["clue_id"]
                    alias = "H" + str(len(self.forward["clue_id"]) + 1)
                    self.forward["clue_id"][real] = alias
                    self.reverse["clue_id"][alias] = real
            elif tool in {"fetch_page", "review_web"}:
                rows = [data["context"]] if "context" in data else []
                fields = ("context_id",)
            elif tool in DATA_TOOLS:
                # #92: calculate only names contexts already read; instruction text (#43),
                # the catalog (#41) and a finish's gaps (#64) carry no handles at all.
                rows, fields = [], ()
            else:
                raise ValueError("Unexpected planning observation")
            if tool in DATA_TOOLS:
                # A provided tool's sources may carry locators (#91 follow-up).
                for real in _nested_refs(data):
                    self._alias("ref_id", real)
            if tool == "read_context" and "continued" in data:
                # A read that went on into the next position (#91) also issued its locator.
                self._alias("ref_id", data["continued"]["ref_id"])
            for row in rows:
                for key in fields:
                    self._alias(key, row[key])

    def _alias(self, key, real):
        table = self.forward[key]
        if real not in table:
            alias = PREFIXES[key] + str(len(table) + 1)
            table[real], self.reverse[key][alias] = alias, real

    def project(self, value):
        if isinstance(value, list):
            return [self.project(child) for child in value]
        if isinstance(value, dict):
            return {
                key: self.forward[FIELDS[key]][child]
                if key in FIELDS
                else [self.forward["context_id"][item] for item in child]
                if key == "context_ids"
                else self.project(child)
                for key, child in value.items()
            }
        return value

    def expand(self, action):
        """Unknown, wrong-kind or canonical bypass identifiers cannot resolve."""
        action = deepcopy(action)
        tool, args = action["tool"], action["arguments"]
        if tool == "read_context":
            args["ref_id"] = self.reverse["ref_id"][args["ref_id"]]
        elif tool == "document_outline":
            args["doc_id"] = self.reverse["doc_id"][args["doc_id"]]
        elif tool == "fetch_page":
            args["result_id"] = self.reverse["result_id"][args["result_id"]]
        elif tool == "review_web":
            args["clue_id"] = self.reverse["clue_id"][args["clue_id"]]
            args["context_id"] = self.reverse["context_id"][args["context_id"]]
        elif tool == "calculate":
            if type(args.get("inputs")) is not list:
                raise ValueError("Invalid context handles")
            for item in args["inputs"]:
                item["context_id"] = self.reverse["context_id"][item["context_id"]]
        elif tool == "finish":
            if type(args["context_ids"]) is not list:
                raise ValueError("Invalid context handles")
            args["context_ids"] = [self.reverse["context_id"][i] for i in args["context_ids"]]
        return action
