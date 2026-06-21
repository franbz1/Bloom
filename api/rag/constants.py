"""Compile-time constants for the RAG module.

These values are part of the module's design, not deployment configuration, so
they live here as plain constants instead of environment variables. Only
secrets and deployment-specific values (API keys, the database connection,
tracing toggles) belong in `Settings`.
"""

from __future__ import annotations

# --- Model selection (OpenAI) ---
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"

# --- Chunking (Chonkie) ---
CHUNK_STRATEGY = "recursive"  # recursive | token | sentence | semantic
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64

# --- Vector store ---
COLLECTION_NAME = "bloom_documents"
