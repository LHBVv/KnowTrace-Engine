"""Application-owned actions from native Chat Completions tool replies.

One action per reply, or a bounded batch where the route declared parallel calls.
Tool declarations come only from the active route's schema. Model decoding is
not authorization: canonical actions are still checked by the planner/session.
"""

import json
from copy import deepcopy


def _resolved(schema, value):
    if isinstance(value, list):
        return [_resolved(schema, item) for item in value]
    if not isinstance(value, dict):
        return value
    if "$ref" in value:
        ref = value["$ref"]
        if not ref.startswith("#/$defs/") or set(value) != {"$ref"}:
            raise ValueError("Unsupported action schema reference")
        return _resolved(schema, schema["$defs"][ref.removeprefix("#/$defs/")])
    return {key: _resolved(schema, child) for key, child in value.items() if key != "default"}


def _strict(value):
    if isinstance(value, dict):
        if value.get("type") == "object":
            value["additionalProperties"] = False
            value["required"] = list(value.get("properties", {}))
        for child in value.values():
            _strict(child)
    elif isinstance(value, list):
        for child in value:
            _strict(child)
    return value


def action_tools(schema):
    """Split the current single-action route into strict function definitions.

    Optional defaulted fields become explicit required values in tools mode.
    The original JSON action protocol and its defaults remain unchanged.
    """
    result = []
    for branch in schema.get("oneOf", [schema]):
        action = _resolved(schema, branch)
        if not isinstance(action, dict):
            raise ValueError("Invalid action schema")
        props = action["properties"]
        name = props["tool"]["const"]
        if type(name) is not str or any(row["function"]["name"] == name for row in result):
            raise ValueError("Invalid action tool name")
        result.append(
            dict(
                type="function",
                function=dict(
                    name=name,
                    strict=True,
                    parameters=_strict(deepcopy(props["arguments"])),
                ),
            )
        )
    if not result:
        raise ValueError("Empty action route")
    return result


def _route_values(value, schema):
    """Recheck the route's required keys and enum narrowing before canonical validation."""
    if type(value) is dict:
        props = schema.get("properties", {})
        if set(value) != set(props):
            raise ValueError("Unexpected native arguments")
        for key, child in value.items():
            _route_values(child, props[key])
    elif type(value) is list:
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            raise ValueError("Too many native arguments")
        for child in value:
            _route_values(child, schema.get("items", {}))
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError("Argument is outside the active action route")
    if "const" in schema and value != schema["const"]:
        raise ValueError("Argument is outside the active action route")


def native_action(response, tools):
    """Decode exactly one complete function call, without retries or side effects."""
    return native_actions(response, tools)[0]


def native_actions(response, tools, limit=1):
    """Decode 1 to ``limit`` complete function calls in reply order (#40).

    More than one only where the request declared parallel calls; nothing runs here.
    """
    if type(response) is not dict or type(response.get("choices")) is not list:
        raise ValueError("Invalid native response")
    choices = response["choices"]
    if len(choices) != 1 or choices[0].get("finish_reason") != "tool_calls":
        raise ValueError("Incomplete native action")
    message = choices[0]["message"]
    if (
        type(message) is not dict
        or message.get("role", "assistant") != "assistant"
        or message.get("content") not in (None, "")
        or message.get("refusal") is not None
        or "function_call" in message
    ):
        raise ValueError("Unexpected native message")
    calls = message.get("tool_calls")
    if type(calls) is not list or not 1 <= len(calls) <= limit:
        raise ValueError("Unexpected number of native actions")
    allowed = {tool["function"]["name"]: tool["function"]["parameters"] for tool in tools}
    ids = set()
    actions = []
    for position, call in enumerate(calls):
        # DeepSeek numbers each call ("index"); any other field is unexpected.
        if (
            type(call) is not dict
            or set(call) - {"index"} != {"id", "type", "function"}
            or "index" in call
            and (type(call["index"]) is not int or call["index"] != position)
            or call["type"] != "function"
            or type(call["id"]) is not str
            or not 1 <= len(call["id"].encode("utf-8")) <= 256
            or call["id"] in ids
        ):
            raise ValueError("Invalid native function call")
        ids.add(call["id"])
        actions.append(_call_action(call["function"], allowed))
    return actions


def _call_action(function, allowed):
    if type(function) is not dict or set(function) != {"name", "arguments"}:
        raise ValueError("Invalid native function")
    name, arguments = function["name"], function["arguments"]
    if (
        type(name) is not str
        or name not in allowed
        or type(arguments) is not str
        or len(arguments.encode("utf-8")) > 8192
    ):
        raise ValueError("Native action is outside the active route")

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Repeated argument")
            result[key] = value
        return result

    def reject_constant(_):
        raise ValueError("Invalid JSON constant")

    args = json.loads(arguments, object_pairs_hook=unique, parse_constant=reject_constant)
    if type(args) is not dict:
        raise ValueError("Native arguments must be an object")
    _route_values(args, allowed[name])
    return dict(tool=name, arguments=args)
