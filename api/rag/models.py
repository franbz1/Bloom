"""Data models returned by the facade.

Lightweight types (dataclasses) so the package consumer works with clear
objects instead of loose tuples or dicts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SourceChunk:
    """A retrieved chunk, with its provenance and score."""

    content: str
    source: str
    chunk_index: int | None = None
    page: int | None = None
    section_heading: str | None = None
    tags: list[str] = field(default_factory=list)
    start_index: int | None = None
    end_index: int | None = None
    score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RAGResult:
    """Result of a RAG query: generated text + chunks that back it up."""

    answer: str
    sources: list[SourceChunk]
    question: str
