"""Shared pytest fixtures and helpers.

Unit tests run with no external services. Integration tests (marked
`@pytest.mark.integration`) need Postgres + an OpenAI key; they skip
automatically when either is unavailable, so a bare `pytest` stays green.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def openai_available() -> bool:
    """True if an OpenAI key is reachable (env or .env via Settings)."""
    if os.environ.get("OPENAI_API_KEY"):
        return True
    try:
        from rag.config import get_settings

        return bool(get_settings().openai_api_key)
    except Exception:
        return False


def db_reachable() -> bool:
    """True if the configured Postgres accepts a connection within ~2s."""
    try:
        import psycopg

        from agents.checkpointer import to_libpq_uri
        from rag.config import get_settings

        uri = to_libpq_uri(get_settings().database_url)
        with psycopg.connect(uri, connect_timeout=2):
            return True
    except Exception:
        return False


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "integration: requires live Postgres + OpenAI (RAG retrieval / agent).",
    )


@pytest.fixture(scope="session")
def sample_prompts():
    from agents.sample_prompts import SAMPLE_PROMPTS

    return SAMPLE_PROMPTS


@pytest.fixture(scope="session")
def rag_pipeline():
    """A RAGPipeline with the knowledge base ingested (ingests once if empty)."""
    if not openai_available():
        pytest.skip("OPENAI_API_KEY not configured")
    if not db_reachable():
        pytest.skip("Postgres not reachable")

    from rag import RAGPipeline

    rag = RAGPipeline()
    if not rag.retrieve("password", k=1):
        rag.ingest_directory(str(DATA_DIR))
    return rag
