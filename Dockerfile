# Minimal KnowTrace engine image (#51): Linux, default dependencies only, no models and no
# Compose. The full engine image with local models, Compose and tracing is #23 (K8).
#
#   docker build --target engine -t knowtrace-engine .
#   docker run --rm knowtrace-engine                      # python -m kb_agent --help
#   docker build --target test -t knowtrace-engine-test .
#   docker run --rm knowtrace-engine-test                 # default pytest run
FROM python:3.12-slim@sha256:aa943ce411423c7582288f18707ff66eddcbaeb510502d747a72aeb34f30d159 AS engine

ENV PYTHONUTF8=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_NO_ENV_FILE=1 \
    UV_NO_CACHE=1 \
    UV_PYTHON=/usr/local/bin/python3.12 \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    ANONYMIZED_TELEMETRY=false \
    LANGSMITH_TRACING=false \
    LANGCHAIN_TRACING_V2=false \
    PYTHONPATH=/app/src \
    PATH=/opt/venv/bin:$PATH

# The same uv release as CI; the engine runs as an unprivileged user that owns /app.
RUN pip install uv==0.11.26 \
    && useradd --create-home --uid 10001 knowtrace \
    && mkdir /app /data && chown knowtrace:knowtrace /app /data
WORKDIR /app
COPY --chown=knowtrace:knowtrace pyproject.toml uv.lock ./
RUN uv sync --locked --no-default-groups --extra postgres --extra hosted
# ChromaDB is reviewed for embedded local use only; keep it out of the serving image.
RUN python -c "import importlib.util, sys; sys.exit('unexpected chromadb in engine image' if importlib.util.find_spec('chromadb') else 0)"
COPY --chown=knowtrace:knowtrace src ./src
COPY --chown=knowtrace:knowtrace docker ./docker
USER knowtrace
CMD ["python", "-m", "kb_agent", "--help"]

# Default tests without models, as CI runs them; git is needed by the repository-guard tests.
FROM engine AS test
USER root
RUN apt-get update \
    && apt-get install --yes --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* \
    && uv sync --locked --no-default-groups --group dev --extra postgres --extra hosted
COPY --chown=knowtrace:knowtrace README.md ./
COPY --chown=knowtrace:knowtrace scripts ./scripts
COPY --chown=knowtrace:knowtrace eval ./eval
COPY --chown=knowtrace:knowtrace proto ./proto
COPY --chown=knowtrace:knowtrace tests ./tests
USER knowtrace
CMD ["python", "-m", "pytest"]
