"""Observability setup with LangSmith.

LangChain emits traces automatically when certain environment variables are
present. Here we set them in-process from `Settings`, so the package user only
has to populate their `.env` and call `setup_tracing()` (the facade does it for
them).
"""

from __future__ import annotations

import os

from .config import Settings, get_settings


def setup_tracing(settings: Settings | None = None) -> bool:
    """Enable LangSmith tracing if configured.

    Returns True if tracing was enabled.
    """
    settings = settings or get_settings()

    if not settings.langsmith_tracing:
        return False

    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGCHAIN_TRACING_V2"] = "true"  # legacy alias still read by LangChain
    os.environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    if settings.langsmith_api_key:
        os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key

    return True
