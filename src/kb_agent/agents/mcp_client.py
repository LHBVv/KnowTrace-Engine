"""MCP client (K6, #41): read-only tools of an MCP server for the synchronous agent.

The agent runs in worker threads; the MCP SDK is async. One background thread owns an
event loop and the client session for the server's whole lifetime (the SDK's transports
must be entered and left in one task), and calls are queued to it. A tool is offered only
when the configuration names it, the server annotates it read-only and closed-world, and
its input schema has exactly the properties and types the engine pinned for it. Arguments
are checked against the server's own schema before a call; a reply must be structured
content within the size limit. Any failure is an McpError with a fixed code, which the
tool session turns into an observation: the planner goes on without the tool.
"""

import asyncio
import json
import threading
import time
from concurrent.futures import Future

from kb_agent.retrieval.checkpoints import checkpoint

MCP_ERRORS = {"MCP_UNAVAILABLE", "MCP_TOOL_ERROR", "MCP_TIMEOUT", "MCP_RESULT_INVALID"}
START_SECONDS = 60
CALL_SECONDS = 15
MAX_ARGUMENT_BYTES = 2048
MAX_RESULT_BYTES = 12 * 1024
_JSON_TYPES = {"string": str, "integer": int, "boolean": bool}


class McpError(ValueError):
    def __init__(self, code):
        if code not in MCP_ERRORS:
            raise ValueError("Unknown MCP error")
        self.code = code
        super().__init__(code)


def accepted(tool, contracts):
    """A listed tool the engine may offer: named, read-only, closed-world, pinned schema."""
    contract = contracts.get(tool.name)
    notes = tool.annotations
    schema = tool.input_schema
    if (
        contract is None
        or notes is None
        or notes.read_only_hint is not True
        or notes.open_world_hint is not False
        or type(schema) is not dict
        or schema.get("type") != "object"
        or set(schema.get("properties", {})) != set(contract)
    ):
        return False
    return all(
        type(spec) is dict and spec.get("type") == contract[name]
        for name, spec in schema["properties"].items()
    )


def checked_arguments(arguments, schema):
    """The call's arguments against the server's declared schema, before anything is sent."""
    from jsonschema import Draft202012Validator

    encoded = json.dumps(arguments, ensure_ascii=False, allow_nan=False)
    if (
        type(arguments) is not dict
        or len(encoded.encode("utf-8")) > MAX_ARGUMENT_BYTES
        # A server schema may leave extra properties open; the pinned names are all we send.
        or set(arguments) - set(schema.get("properties", {}))
    ):
        raise McpError("MCP_TOOL_ERROR")
    if any(error for error in Draft202012Validator(schema).iter_errors(arguments)):
        raise McpError("MCP_TOOL_ERROR")
    return json.loads(encoded)


class McpTools:
    """The accepted tools of one MCP server, started on first use and kept until close."""

    def __init__(self, server, *, contracts, connect=None):
        # ``server`` is what mcp.Client takes: StdioServerParameters, or an in-process
        # server in tests. ``contracts``: tool name -> {property: JSON type}.
        self.server, self.contracts = server, contracts
        self._connect = connect
        self._lock = threading.Lock()
        self._loop = self._thread = self._jobs = self._serving = None
        self._tools = None
        self._failed = False

    def _client(self):
        if self._connect is not None:
            return self._connect()
        from mcp import Client

        return Client(self.server, read_timeout_seconds=CALL_SECONDS)

    async def _serve(self, ready):
        self._jobs = asyncio.Queue()
        try:
            async with self._client() as client:
                listed = (await client.list_tools()).tools
                ready.set_result({t.name: t for t in listed if accepted(t, self.contracts)})
                while (job := await self._jobs.get()) is not None:
                    name, arguments, reply = job
                    try:
                        reply.set_result(
                            await client.call_tool(
                                name, arguments, read_timeout_seconds=CALL_SECONDS
                            )
                        )
                    except Exception as exc:
                        reply.set_exception(exc)
        except Exception as exc:
            if not ready.done():
                ready.set_exception(exc)
        finally:
            self._failed = True  # Nothing serves the queue any more.

    def _start(self):
        with self._lock:
            if self._tools is not None or self._failed:
                return
            self._loop = asyncio.new_event_loop()
            self._thread = threading.Thread(
                target=self._loop.run_forever, name="kb-agent-mcp", daemon=True
            )
            self._thread.start()
            ready = Future()
            self._serving = asyncio.run_coroutine_threadsafe(self._serve(ready), self._loop)
            try:
                self._tools = ready.result(timeout=START_SECONDS)
            except Exception:
                self._failed = True

    def offered(self):
        """Names of the accepted tools; starts the server on first use, empty if it cannot."""
        self._start()
        return set(self._tools or ())

    def call(self, name, arguments, *, seconds=CALL_SECONDS):
        """Structured content of one call, or McpError; waits with cooperative checks."""
        self._start()
        tool = (self._tools or {}).get(name)
        loop, jobs = self._loop, self._jobs
        if tool is None or self._failed or loop is None or jobs is None:
            raise McpError("MCP_UNAVAILABLE")
        sent = checked_arguments(arguments, tool.input_schema)
        reply = Future()
        loop.call_soon_threadsafe(jobs.put_nowait, (name, sent, reply))
        deadline = time.monotonic() + min(seconds, CALL_SECONDS)
        while not reply.done():
            checkpoint()  # The request's own cancellation or deadline wins.
            if time.monotonic() >= deadline:
                raise McpError("MCP_TIMEOUT")
            try:
                reply.result(timeout=0.2)
            except TimeoutError:
                continue
            except Exception:
                break
        try:
            result = reply.result()
        except Exception:
            # A protocol error while the session lives is this call's; otherwise it is gone.
            raise McpError("MCP_UNAVAILABLE" if self._failed else "MCP_TOOL_ERROR") from None
        content = result.structured_content
        if result.is_error:
            raise McpError("MCP_TOOL_ERROR")
        if type(content) is not dict:
            raise McpError("MCP_RESULT_INVALID")
        encoded = json.dumps(content, ensure_ascii=False, allow_nan=False)
        if len(encoded.encode("utf-8")) > MAX_RESULT_BYTES:
            raise McpError("MCP_RESULT_INVALID")
        return json.loads(encoded)

    def close(self):
        """Leave the client (its server process stops), then stop the loop thread."""
        with self._lock:
            loop, thread, serving = self._loop, self._thread, self._serving
            self._loop = self._thread = self._serving = None
            self._failed = True
        if loop is None or thread is None or serving is None:
            return
        if self._jobs is not None:
            loop.call_soon_threadsafe(self._jobs.put_nowait, None)
        try:
            serving.result(timeout=10)
        except Exception:
            serving.cancel()
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5)
