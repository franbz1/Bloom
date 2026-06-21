"""Postgres-backed checkpointer for the Bloom security agent.

Persists the agent's conversation state (session memory) in the same Postgres
database used by the vector store, read from `rag.config.Settings.database_url`.
This gives session memory that survives process restarts (a "Plus" item in the
test brief).

We keep a long-lived connection pool for the process lifetime and run `setup()`
once to create the checkpoint tables if they don't exist (idempotent).

Reference: https://docs.langchain.com/langsmith/configure-checkpointer
"""

from __future__ import annotations

import logging
from functools import lru_cache

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg_pool import ConnectionPool

from rag.config import get_settings

from .config import CHECKPOINTER_POOL_MAX_SIZE

logger = logging.getLogger("bloom.agent")

# PostgresSaver runs each operation as its own transaction and uses the
# server-side protocol directly, so the connections must be autocommit and must
# not cache prepared statements.
_CONNECTION_KWARGS = {"autocommit": True, "prepare_threshold": 0}


def to_libpq_uri(database_url: str) -> str:
    """Convert a SQLAlchemy-style URL to the libpq form psycopg expects.

    `langchain-postgres` uses ``postgresql+psycopg://…``; psycopg / PostgresSaver
    want plain ``postgresql://…``.
    """
    return database_url.replace("postgresql+psycopg://", "postgresql://", 1)


@lru_cache(maxsize=1)
def get_postgres_checkpointer() -> PostgresSaver:
    """Build (once) the Postgres checkpointer from ``DATABASE_URL``.

    The connection pool is opened for the lifetime of the process and the
    checkpoint tables are created on first use.
    """
    uri = to_libpq_uri(get_settings().database_url)

    pool = ConnectionPool(
        conninfo=uri,
        max_size=CHECKPOINTER_POOL_MAX_SIZE,
        kwargs=_CONNECTION_KWARGS,
        open=False,
    )
    pool.open()

    # The langgraph stubs expect a dict-row pool; our default pool works at
    # runtime (PostgresSaver sets its own row factory per operation).
    checkpointer = PostgresSaver(pool)  # type: ignore[arg-type]  # stub row-type mismatch
    checkpointer.setup()  # create checkpoint tables if missing (idempotent)
    logger.info("postgres checkpointer ready (pool max_size=%d)", CHECKPOINTER_POOL_MAX_SIZE)
    return checkpointer
