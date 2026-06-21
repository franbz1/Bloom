"""Constants for the Bloom security agent.

Design-time configuration for the agent lives here (model, determinism knobs,
retrieval and the external holidays API). Secrets and the DB connection stay in
`rag.config.Settings` (read from the environment / `.env`).
"""

from __future__ import annotations

# --- Identity ---
AGENT_NAME = "bloom-security-agent"

# --- Model ---
CHAT_MODEL = "gpt-5.4-mini-2026-03-17"
# Determinism knobs (temperature / top_p) are exposed via Settings so they can
# be tuned per environment (env vars TEMPERATURE / TOP_P) — see rag.config.

# --- Retrieval ---
RETRIEVAL_K = 4
# pgvector returns cosine DISTANCE (lower = closer). A best hit above this is
# treated as low-confidence, so the agent hedges or routes to support instead
# of answering from a weak match.
RETRIEVAL_MAX_DISTANCE = 0.6

# --- Checkpointer (session memory persisted in Postgres) ---
# Reuses the same Postgres as the vector store (rag.config.Settings.database_url).
CHECKPOINTER_POOL_MAX_SIZE = 10

# --- US Federal Holidays public API (Nager.Date) — the single external API ---
HOLIDAYS_API_BASE = "https://date.nager.at/api/v3"
HOLIDAYS_COUNTRY_CODE = "US"
HTTP_TIMEOUT_SECONDS = 5.0
