"""RAG module facade.

Single, reusable entry point. Composes embeddings + chunking + vector store +
generation behind a small interface:

    rag = RAGPipeline()
    rag.ingest_directory("data")
    result = rag.query("What is X?")
    print(result.answer)
    for s in result.sources:
        print(s.source, s.score)

Every subsystem is injectable, so in tests you can pass doubles without touching
the class. By default it self-configures from `Settings` (env / .env).
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document

from .chunking import ChunkingStrategy
from .config import Settings, get_settings
from .embeddings import build_embeddings
from .generation import Generator
from .loaders import iter_source_files, load_file, load_pdf_pages
from .models import RAGResult, SourceChunk
from .observability import setup_tracing
from .vectorstore import VectorStore


class RAGPipeline:
    """Reusable interface to index documents and query them with RAG."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        chunking: ChunkingStrategy | None = None,
        vector_store: VectorStore | None = None,
        generator: Generator | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        setup_tracing(self.settings)

        self.chunking = chunking or ChunkingStrategy()
        self.vector_store = vector_store or VectorStore(
            embeddings=build_embeddings(self.settings), settings=self.settings
        )
        self.generator = generator or Generator(self.settings)

    # ------------------------------------------------------------------ ingest
    def ingest_text(self, text: str, *, source: str, **metadata) -> list[str]:
        """Chunk and index a text. Returns the chunk IDs."""
        chunks = self.chunking.split_text(text, source=source, extra_metadata=metadata or None)
        return self.vector_store.add_documents(chunks)

    def ingest_file(self, path: str | Path) -> list[str]:
        """Load, chunk and index a document (text or PDF).

        PDFs are indexed page by page so each chunk carries its `page` number
        for citation; text files are indexed as a single document.
        """
        p = Path(path)
        if p.suffix.lower() == ".pdf":
            ids: list[str] = []
            for page, text in load_pdf_pages(p):
                if text.strip():
                    ids.extend(self.ingest_text(text, source=str(p), page=page))
            return ids
        text, source = load_file(p)
        return self.ingest_text(text, source=source)

    def ingest_directory(self, directory: str | Path) -> dict[str, int]:
        """Index every supported document under a directory (recursive).

        Returns a `source -> number of indexed chunks` map.
        """
        report: dict[str, int] = {}
        for path in iter_source_files(directory):
            ids = self.ingest_file(path)
            report[str(path)] = len(ids)
        return report

    # --------------------------------------------------------------- retrieval
    def retrieve(self, query: str, k: int = 4) -> list[SourceChunk]:
        """Retrieve the most relevant chunks with their sourcing and score."""
        hits = self.vector_store.similarity_search_with_score(query, k=k)
        return [self._to_source_chunk(doc, score) for doc, score in hits]

    # ---------------------------------------------------------------- full RAG
    def query(self, question: str, k: int = 4) -> RAGResult:
        """Full RAG: retrieve, generate a cited answer and return the sources."""
        sources = self.retrieve(question, k=k)
        answer = self.generator.generate(question, sources)
        return RAGResult(answer=answer, sources=sources, question=question)

    # ----------------------------------------------------------------- helpers
    @staticmethod
    def _to_source_chunk(doc: Document, score: float | None) -> SourceChunk:
        meta = doc.metadata or {}
        return SourceChunk(
            content=doc.page_content,
            source=meta.get("source", "unknown"),
            chunk_index=meta.get("chunk_index"),
            page=meta.get("page"),
            section_heading=meta.get("section_heading"),
            tags=meta.get("tags") or [],
            start_index=meta.get("start_index"),
            end_index=meta.get("end_index"),
            score=score,
            metadata=meta,
        )

    def reset(self) -> None:
        """Drop the indexed collection (clean reindex / tests)."""
        self.vector_store.delete_collection()
