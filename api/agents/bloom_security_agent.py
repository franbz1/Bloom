"""Bloom security agent.

Built with LangChain's `create_agent` abstraction (not a hand-rolled graph).
The agent is given two tools — `search_knowledge_base` (RAG grounding) and
`get_us_federal_holidays` (the single external API) — a warm, login/security
system prompt, and an observability middleware. LangSmith tracing is enabled
from `.env` via `setup_tracing()`.

Exposed entry points:
- `build_agent(checkpointer=...)`: programmatic use (tests, demo, API server).
- `make_graph(...)`: zero/one-arg factory referenced by `langgraph.json` so the
  LangGraph server can construct and serve the agent (the platform provides its
  own persistence, so no checkpointer is passed there).
"""

from __future__ import annotations

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from rag.config import get_settings
from rag.observability import setup_tracing

from .checkpointer import get_postgres_checkpointer
from .config import AGENT_NAME, CHAT_MODEL
from .middleware import ObservabilityMiddleware
from .prompts import SYSTEM_PROMPT
from .tools import get_us_federal_holidays, search_knowledge_base

# Sentinel: build_agent(checkpointer=DEFAULT) -> use the Postgres checkpointer.
DEFAULT = object()


def build_agent(
    checkpointer=DEFAULT, *, temperature: float | None = None, top_p: float | None = None
):
    """Build (compile) the Bloom security agent.

    Args:
        checkpointer: session-memory backend.
            - Omit it (DEFAULT) to persist sessions in Postgres (DATABASE_URL).
            - Pass ``None`` to disable in-code persistence (e.g. when the
              LangGraph platform injects its own — see `make_graph`).
            - Pass a specific checkpointer instance to override.
        temperature / top_p: determinism knobs. Default to the env-configurable
            values in `Settings` (TEMPERATURE / TOP_P); pass to override per build.
    """
    setup_tracing()  # enable LangSmith if configured in .env

    if checkpointer is DEFAULT:
        checkpointer = get_postgres_checkpointer()

    settings = get_settings()
    model = ChatOpenAI(
        model=CHAT_MODEL,
        api_key=SecretStr(settings.openai_api_key),
        temperature=settings.temperature if temperature is None else temperature,
        top_p=settings.top_p if top_p is None else top_p,
    )

    return create_agent(
        model=model,
        tools=[search_knowledge_base, get_us_federal_holidays],
        system_prompt=SYSTEM_PROMPT,
        middleware=[ObservabilityMiddleware()],
        checkpointer=checkpointer,
        name=AGENT_NAME,
    )


def make_graph(config=None):
    """Factory for the LangGraph server (`langgraph.json`).

    The LangGraph server manages persistence itself, so we pass no checkpointer
    here. To make the server persist to *this* project's Postgres, point the
    deployment at it with the `POSTGRES_URI_CUSTOM` env var (see `.env.example`).
    """
    return build_agent(checkpointer=None)
