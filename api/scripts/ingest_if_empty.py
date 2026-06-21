"""Ingest the knowledge-base PDFs into pgvector, but only if it's empty.

Run on container start so the agent's `search_knowledge_base` tool has data to
retrieve. Idempotent: if the collection already has documents we skip, so
restarts don't re-embed (which would cost OpenAI calls and create duplicates).
"""

from __future__ import annotations

from rag import RAGPipeline


def main() -> None:
    rag = RAGPipeline()

    # A similarity search against an empty collection returns []. One cheap
    # embedding call tells us whether we've already ingested.
    if rag.retrieve("account login password", k=1):
        print("[ingest] knowledge base already populated — skipping.")
        return

    print("[ingest] empty knowledge base — indexing data/ ...")
    report = rag.ingest_directory("data")
    total = sum(report.values())
    for source, n_chunks in report.items():
        print(f"  {source}: {n_chunks} chunks")
    print(f"[ingest] done — {total} chunks indexed from {len(report)} files.")


if __name__ == "__main__":
    main()
