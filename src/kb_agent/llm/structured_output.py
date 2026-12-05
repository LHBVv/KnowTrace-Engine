"""兼容模型服务的 Chat Completions JSON Schema 请求包装。"""

from copy import deepcopy


def schema_response_format(schema, name):
    # Schema 位于 response_format.json_schema.schema；顶层 schema 不满足请求契约。
    return {
        "type": "json_schema",
        "json_schema": {"name": name, "strict": True, "schema": deepcopy(schema)},
    }
