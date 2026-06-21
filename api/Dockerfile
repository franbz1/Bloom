# LangGraph API for the Bloom security agent.
FROM python:3.11-slim

# uv for fast, lockfile-faithful installs.
RUN pip install --no-cache-dir uv

WORKDIR /app

# Install dependencies first (better layer caching). The local package builds
# from rag/ + agents/, so they must be present before `uv sync`.
COPY pyproject.toml uv.lock README.md ./
COPY rag ./rag
COPY agents ./agents
# `[inmem]` extra pulls langgraph-cli, needed by `langgraph dev`.
RUN uv sync --frozen --extra dev

# App code & assets.
COPY langgraph.json ./
COPY data ./data
COPY scripts ./scripts
COPY docker-entrypoint.sh ./
RUN chmod +x docker-entrypoint.sh

EXPOSE 2024
ENTRYPOINT ["./docker-entrypoint.sh"]
