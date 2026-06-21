"""Centralized configuration for the RAG module.

Reads environment variables (and `.env`) with pydantic-settings, following the
documented pattern: https://docs.pydantic.dev/latest/concepts/pydantic_settings/

Only secrets and deployment-specific values live here. Everything that is part
of the module's design (model names, chunking parameters, collection name, ...)
is a plain constant in `rag.constants`. Field names map to environment variables
case-insensitively, so `openai_api_key` is populated from `OPENAI_API_KEY` —
no aliases needed.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """RAG runtime configuration, populated from the environment / `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Required secret.
    openai_api_key: str

    # Postgres + pgvector connection (defaults to the local docker-compose DB).
    database_url: str = "postgresql+psycopg://bloom:bloom@localhost:5432/bloom"

    # Determinism knobs for the chat model (override via env: TEMPERATURE/TOP_P).
    temperature: float = 0.0
    top_p: float = 1.0

    # Optional LangSmith observability.
    langsmith_tracing: bool = False
    langsmith_api_key: str = ""
    langsmith_project: str = "bloom-rag"
    langsmith_endpoint: str = "https://api.smith.langchain.com"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a single (cached) `Settings` instance."""
    # Fields are populated from the environment / `.env` by pydantic-settings,
    # so no constructor arguments are required at the call site.
    return Settings()  # type: ignore[call-arg]  # values sourced from env
