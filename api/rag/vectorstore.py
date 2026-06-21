"""Vector store on top of PostgreSQL + pgvector.

Wraps langchain-postgres' `PGVector` to expose a small, stable surface to the
rest of the package: index documents and run similarity search returning the
score as well (useful for sourcing and for threshold filtering).
"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_postgres import PGVector

from .config import Settings, get_settings
from .constants import COLLECTION_NAME


class VectorStore:
    """Vector store backed by Postgres/pgvector."""

    def __init__(
        self,
        embeddings: Embeddings,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embeddings = embeddings
        self._store = PGVector(
            embeddings=embeddings,
            collection_name=COLLECTION_NAME,
            connection=self.settings.database_url,
            use_jsonb=True,
            # Create the `vector` extension and the tables if they don't exist.
            create_extension=True,
        )

    def add_documents(self, documents: list[Document]) -> list[str]:
        """Index (already chunked) documents and return their IDs."""
        if not documents:
            return []
        return self._store.add_documents(documents)

    def similarity_search_with_score(self, query: str, k: int = 4) -> list[tuple[Document, float]]:
        """Similarity search returning each result's distance alongside it."""
        return self._store.similarity_search_with_score(query, k=k)

    def delete_collection(self) -> None:
        """Drop and recreate the collection (clean reindex / tests).

        Recreating it leaves the store immediately usable for a fresh ingest;
        otherwise the next `add_documents` would fail with "Collection not found".
        """
        self._store.delete_collection()
        self._store.create_collection()
