"""Bloom RAG module.

Reusable building block that wraps a Retrieval-Augmented Generation pipeline
built on top of LangChain, Chonkie (chunking), OpenAI embeddings and a
PostgreSQL/pgvector vector store, with observability via LangSmith.

Typical usage::

    from rag import RAGPipeline

    rag = RAGPipeline()
    rag.ingest_directory("data")
    result = rag.query("Can I unlock my account myself after a lockout?")
    print(result.answer)
"""

from .config import Settings, get_settings
from .facade import RAGPipeline
from .models import RAGResult, SourceChunk

__all__ = [
    "RAGPipeline",
    "RAGResult",
    "SourceChunk",
    "Settings",
    "get_settings",
]
