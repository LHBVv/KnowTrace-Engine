"""Assemble the engine gRPC server: auth, EngineService, standard health, loopback or TLS.

Plaintext is accepted only on a loopback address; any other bind address needs the TLS
certificate and key files from the configuration. Health starts NOT_SERVING and flips to
SERVING once the retrieval runtime is ready, so an orchestrator never routes to a cold
instance. Nothing here reads the token value; the interceptor compares it per call.
"""

from concurrent import futures

import grpc
from grpc_health.v1 import health, health_pb2, health_pb2_grpc

from kb_agent.grpc_service.auth import ServiceAuth
from kb_agent.grpc_service.servicer import EngineServicer
from knowtrace.engine.v1 import engine_pb2_grpc

SERVICE = "knowtrace.engine.v1.EngineService"
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})
MAX_MESSAGE_BYTES = 4 * 1024 * 1024  # The contract's cap for a serialized import request.


class ServerConfigError(ValueError):
    """Content-free startup failures: the code names what the configuration lacks."""

    def __init__(self, code):
        self.code = code
        super().__init__(code)


def tls_credentials(settings):
    """Server credentials from the configured certificate and key, or None for loopback."""
    certificate, key = settings.grpc_tls_cert_file, settings.grpc_tls_key_file
    if certificate is None and key is None:
        return None
    if certificate is None or key is None:
        raise ServerConfigError("GRPC_TLS_INCOMPLETE")
    try:
        return grpc.ssl_server_credentials([(key.read_bytes(), certificate.read_bytes())])
    except (OSError, ValueError):
        raise ServerConfigError("GRPC_TLS_UNREADABLE") from None


class EngineServer:
    def __init__(
        self,
        settings,
        worker,
        *,
        pipeline=None,
        credentials=None,
        host=None,
        port=None,
        busy=None,
        imports=None,
    ):
        if settings.grpc_workspace_id is None or settings.grpc_knowledge_base_id is None:
            raise ServerConfigError("GRPC_SCOPE_REQUIRED")
        self.host = host if host is not None else settings.grpc_host
        self.port = port if port is not None else settings.grpc_port
        self.credentials = credentials
        self.worker = worker
        self.bound_port = None
        self.servicer = EngineServicer(
            worker,
            workspace_id=settings.grpc_workspace_id,
            knowledge_base_id=settings.grpc_knowledge_base_id,
            pipeline=pipeline,
            busy=busy,
            unhealthy=lambda: self.set_ready(False),
            imports=imports,
            checked_events=settings.grpc_checked_events,
        )
        self.health = health.HealthServicer()
        self.server = grpc.server(
            futures.ThreadPoolExecutor(
                max_workers=settings.grpc_max_workers, thread_name_prefix="engine-grpc"
            ),
            interceptors=[ServiceAuth(settings.grpc_token_env)],
            options=[
                ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
                ("grpc.max_send_message_length", MAX_MESSAGE_BYTES),
            ],
        )
        engine_pb2_grpc.add_EngineServiceServicer_to_server(self.servicer, self.server)
        health_pb2_grpc.add_HealthServicer_to_server(self.health, self.server)
        self.set_ready(False)

    def start(self):
        address = f"{self.host}:{self.port}"
        if self.credentials is not None:
            port = self.server.add_secure_port(address, self.credentials)
        elif self.host in LOOPBACK_HOSTS:
            port = self.server.add_insecure_port(address)
        else:
            raise ServerConfigError("GRPC_TLS_REQUIRED")
        if not port:
            raise ServerConfigError("GRPC_BIND_FAILED")
        self.bound_port = port
        self.server.start()
        return port

    def set_ready(self, ready):
        status = (
            health_pb2.HealthCheckResponse.SERVING
            if ready
            else health_pb2.HealthCheckResponse.NOT_SERVING
        )
        self.health.set("", status)
        self.health.set(SERVICE, status)

    def wait(self):
        self.server.wait_for_termination()

    def stop(self, grace=5):
        self.health.enter_graceful_shutdown()
        self.server.stop(grace).wait()
