"""Bearer service-token check on every EngineService call; the health service stays open.

The expected token is read from the configured environment variable on each call, so a
rotated token takes effect without a restart. Comparison is constant-time. The token
value is never logged, echoed or stored.
"""

import hmac
import os

import grpc

from kb_agent.grpc_service.errors import EngineFailure, abort

HEALTH_PREFIX = "/grpc.health.v1.Health/"


def valid_token(value):
    return (
        type(value) is str
        and 1 <= len(value) <= 4096
        and all(32 < ord(character) < 127 for character in value)
    )


def check_authorization(metadata, expected):
    """Return None when the call carries exactly the expected Bearer token."""
    values = [value for key, value in metadata if key.lower() == "authorization"]
    if not values:
        return EngineFailure("AUTH_TOKEN_MISSING")
    if len(values) != 1 or type(values[0]) is not str:
        return EngineFailure("AUTH_TOKEN_INVALID")
    scheme, _, token = values[0].partition(" ")
    if scheme != "Bearer" or not valid_token(token) or not valid_token(expected):
        return EngineFailure("AUTH_TOKEN_INVALID")
    if not hmac.compare_digest(token.encode("utf-8"), expected.encode("utf-8")):
        return EngineFailure("AUTH_TOKEN_INVALID")
    return None


class ServiceAuth(grpc.ServerInterceptor):
    def __init__(self, token_env):
        self.token_env = token_env

    def intercept_service(self, continuation, handler_call_details):
        handler = continuation(handler_call_details)
        if handler is None or handler_call_details.method.startswith(HEALTH_PREFIX):
            return handler
        failure = check_authorization(
            handler_call_details.invocation_metadata, os.environ.get(self.token_env)
        )
        if failure is None:
            return handler
        # Keep the real handler's streaming shape so the client sees a clean status.
        if handler.response_streaming:

            def refuse_stream(request, context):
                abort(context, failure)
                yield  # pragma: no cover - abort raises before any response

            return grpc.unary_stream_rpc_method_handler(
                refuse_stream,
                request_deserializer=handler.request_deserializer,
                response_serializer=handler.response_serializer,
            )

        def refuse(request, context):
            abort(context, failure)

        refuse_call = (
            grpc.stream_unary_rpc_method_handler
            if handler.request_streaming
            else grpc.unary_unary_rpc_method_handler
        )
        return refuse_call(
            refuse,
            request_deserializer=handler.request_deserializer,
            response_serializer=handler.response_serializer,
        )
