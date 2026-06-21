"""Integration tests for the retriever over the real knowledge base.

Marked `integration`: skipped unless Postgres + OpenAI are available (see
conftest). Verifies that at least one relevant chunk is returned for every
sample prompt — the "evaluate script" guarantee from the brief.
"""

from pathlib import Path

import pytest

pytestmark = pytest.mark.integration


def test_retriever_grounds_every_sample_prompt(rag_pipeline, sample_prompts):
    failures = []
    for sp in sample_prompts:
        hits = rag_pipeline.retrieve(sp.question, k=4)
        retrieved = " ".join(Path(h.source).name for h in hits)
        if not any(doc in retrieved for doc in sp.expected_docs):
            failures.append((sp.id, sp.expected_docs, retrieved))

    assert not failures, f"prompts with no expected doc in top-k: {failures}"


def test_retriever_preserves_page_numbers(rag_pipeline):
    hits = rag_pipeline.retrieve("What are the password rules?", k=4)
    assert hits, "expected at least one hit"
    assert any(h.page is not None for h in hits)
    assert all(h.source for h in hits)
