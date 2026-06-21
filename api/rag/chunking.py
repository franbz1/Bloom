"""Chunking strategy based on Chonkie.

Chonkie produces `Chunk`s with offsets (`start_index` / `end_index`) and a token
count. This layer translates those chunks into LangChain `Document`s and, above
all, **preserves the sourcing**: each chunk carries in its metadata where it
comes from (`source`), its position within the document (`chunk_index`) and the
exact character offsets so the citation can be highlighted in the original text.

Chunking parameters are module constants (`rag.constants`); the constructor
accepts overrides, which is handy in tests.
"""

from __future__ import annotations

from typing import Any

from langchain_core.documents import Document

from .constants import CHUNK_OVERLAP, CHUNK_SIZE, CHUNK_STRATEGY
from .metadata import detect_headings, section_heading_for, topic_tags

# Supported strategies -> Chonkie class. Imported lazily so we don't pay the
# cost (e.g. "semantic" models) when they aren't used.
_STRATEGIES = {
    "recursive": "RecursiveChunker",
    "token": "TokenChunker",  # nosec B105  # chunker class name, not a secret
    "sentence": "SentenceChunker",
    "semantic": "SemanticChunker",
}


class ChunkingStrategy:
    """Wraps a Chonkie chunker and emits `Document`s with sourcing."""

    def __init__(
        self,
        strategy: str = CHUNK_STRATEGY,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
    ) -> None:
        self.strategy = strategy
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._chunker = self._build_chunker()

    def _build_chunker(self) -> Any:
        import chonkie

        strategy = self.strategy.lower()
        if strategy not in _STRATEGIES:
            raise ValueError(
                f"Unknown chunking strategy: {strategy!r}. Options: {', '.join(_STRATEGIES)}"
            )

        cls = getattr(chonkie, _STRATEGIES[strategy])

        # Chonkie uses different parameter names per chunker; we pass only what
        # each one accepts to keep a single configuration point.
        if strategy == "token":
            return cls(chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap)
        if strategy == "recursive":
            return cls(chunk_size=self.chunk_size)
        if strategy == "sentence":
            return cls(chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap)
        # semantic and others: use their reasonable default configuration
        return cls()

    def split_text(
        self,
        text: str,
        *,
        source: str,
        extra_metadata: dict[str, Any] | None = None,
    ) -> list[Document]:
        """Chunk `text` and return `Document`s with sourcing metadata.

        Args:
            text: full document content.
            source: origin identifier (path, URL, id...). Goes into the metadata.
            extra_metadata: extra metadata to merge into each chunk.
        """
        chunks = self._chunker(text)
        headings = detect_headings(text)
        documents: list[Document] = []

        for index, chunk in enumerate(chunks):
            start_index = getattr(chunk, "start_index", None)
            metadata: dict[str, Any] = {
                "source": source,
                "chunk_index": index,
                "start_index": start_index,
                "end_index": getattr(chunk, "end_index", None),
                "token_count": getattr(chunk, "token_count", None),
                "chunk_strategy": self.strategy,
                "section_heading": section_heading_for(headings, start_index),
                "tags": topic_tags(chunk.text),
            }
            if extra_metadata:
                metadata.update(extra_metadata)

            documents.append(Document(page_content=chunk.text, metadata=metadata))

        return documents
