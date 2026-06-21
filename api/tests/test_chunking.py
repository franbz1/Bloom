"""Tests for the chunking strategy (requires no DB or OpenAI)."""

from rag.chunking import ChunkingStrategy


def test_chunking_preserves_sourcing():
    strategy = ChunkingStrategy(strategy="recursive", chunk_size=64)

    text = "After 5 incorrect password attempts the account is locked. " * 30
    docs = strategy.split_text(text, source="Login_Security_Items.pdf", extra_metadata={"page": 1})

    assert len(docs) > 1
    for i, doc in enumerate(docs):
        assert doc.metadata["source"] == "Login_Security_Items.pdf"
        assert doc.metadata["chunk_index"] == i
        assert doc.metadata["page"] == 1
        assert doc.metadata["chunk_strategy"] == "recursive"
        assert doc.page_content.strip()
