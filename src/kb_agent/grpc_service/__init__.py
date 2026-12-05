"""Engine-side gRPC service for contract v0 (``proto/knowtrace/engine/v1``, #22).

One instance serves exactly one configured workspace and knowledge base. Every call
except the standard health service carries a Bearer service token; failures are gRPC
statuses whose message is a fixed engine code with an ``EngineError`` detail, never
exception text or paths. Transport and generated code live in ``knowtrace.engine.v1``.
"""
