#!/usr/bin/env sh
# Entrypoint for the LangGraph API container: ingest the KB (once) then serve.
set -e

echo "[entrypoint] ingesting knowledge base if empty..."
uv run python scripts/ingest_if_empty.py || echo "[entrypoint] ingest step failed — continuing to start the server"

echo "[entrypoint] starting LangGraph server on 0.0.0.0:2024"
# --no-reload: the code is static in the image; the file watcher would otherwise
# reload on every in-memory persistence flush and drop in-flight requests
# (browser sees net::ERR_EMPTY_RESPONSE on first load).
exec uv run langgraph dev --host 0.0.0.0 --port 2024 --no-browser --no-reload
