"""Tools for the Bloom security agent.

Two tools, matching the test's scope:

- `search_knowledge_base`: RAG retrieval over the login & security PDFs. This is
  how the agent stays grounded; it returns snippets tagged with document name
  and page so the model can cite them.
- `get_us_federal_holidays`: the single external public API (Nager.Date), used
  for date-sensitive timing questions.

Both tools log their activity for observability (retrieval hits, tool calls),
complementing LangSmith tracing.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import httpx
from langchain.tools import tool

from rag import RAGPipeline

from .config import (
    HOLIDAYS_API_BASE,
    HOLIDAYS_COUNTRY_CODE,
    HTTP_TIMEOUT_SECONDS,
    RETRIEVAL_K,
    RETRIEVAL_MAX_DISTANCE,
)

logger = logging.getLogger("bloom.agent.tools")


@lru_cache(maxsize=1)
def _pipeline() -> RAGPipeline:
    """RAG pipeline, built once and reused across tool calls."""
    return RAGPipeline()


@tool
def search_knowledge_base(query: str) -> str:
    """Search Blossom's login & security knowledge base for grounding.

    Use this for any login/security question (lockouts, passwords, MFA codes,
    remember-me, username recovery, account unlock, sign-up/online-access).
    Returns the most relevant snippets, each tagged with its document name and
    page number so you can cite them. If no confident match is found, returns a
    string starting with "NO_CONFIDENT_MATCH".
    """
    sources = _pipeline().retrieve(query, k=RETRIEVAL_K)

    # Observability: log every retrieval hit (doc + page + score).
    for s in sources:
        logger.info(
            "retrieval_hit doc=%s page=%s score=%.4f",
            Path(s.source).name,
            s.page,
            s.score if s.score is not None else -1.0,
        )

    confident = any(s.score is not None and s.score <= RETRIEVAL_MAX_DISTANCE for s in sources)
    if not sources or not confident:
        return (
            "NO_CONFIDENT_MATCH: the knowledge base has no strong match for this "
            "query. Hedge and suggest a safe next step (self-service reset or "
            "contacting member support)."
        )

    blocks = []
    for i, s in enumerate(sources, start=1):
        doc = Path(s.source).name
        page = f"p.{s.page}" if s.page is not None else "page n/a"
        section = f" — {s.section_heading}" if s.section_heading else ""
        blocks.append(f"[{i}] {doc} ({page}){section}\n{s.content}")
    return "\n\n".join(blocks)


@tool
def get_us_federal_holidays(year: int) -> str:
    """Return the US federal public holidays for a given year (Nager.Date API).

    Use this for date-sensitive timing questions — for example, estimating when
    a member should expect the next step of a password reset that starts on or
    near a federal holiday.
    """
    url = f"{HOLIDAYS_API_BASE}/PublicHolidays/{year}/{HOLIDAYS_COUNTRY_CODE}"
    try:
        resp = httpx.get(url, timeout=HTTP_TIMEOUT_SECONDS)
        resp.raise_for_status()
        data = resp.json()
    except (httpx.HTTPError, ValueError) as exc:  # network, timeout, bad JSON
        logger.warning("holidays_api_error year=%s error=%s", year, exc)
        return (
            f"HOLIDAYS_API_UNAVAILABLE: could not fetch US federal holidays for "
            f"{year} ({exc}). Answer without exact holiday dates and suggest the "
            "member check back the next business day."
        )

    logger.info("holidays_fetched year=%s count=%s", year, len(data))
    lines = [f"- {h['date']}: {h['name']}" for h in data]
    return f"US federal holidays for {year}:\n" + "\n".join(lines)
