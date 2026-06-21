"""Tests for document loading (requires no DB or OpenAI).

Exercises the login & security knowledge-base PDFs under `data/`.
"""

from pathlib import Path

import pytest

from rag.loaders import iter_source_files, load_pdf_pages

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_iter_source_files_finds_the_knowledge_base_pdfs():
    sources = list(iter_source_files(DATA_DIR))
    names = {p.name for p in sources}

    assert sources, "no documents found under data/"
    assert all(p.suffix.lower() == ".pdf" for p in sources)
    # The six login & security PDFs required by the spec.
    assert "Login_Security_Items.pdf" in names
    assert "Magic_Phone_Banking_Training.pdf" in names


def test_load_pdf_pages_returns_numbered_nonempty_pages():
    pdf = DATA_DIR / "Login_Security_Items.pdf"
    pages = load_pdf_pages(pdf)

    assert len(pages) >= 1
    # Page numbers are 1-based and contiguous.
    assert [n for n, _ in pages] == list(range(1, len(pages) + 1))
    # At least one page mentions the lockout policy we rely on for citations.
    full_text = " ".join(text for _, text in pages).lower()
    assert "lock" in full_text and "password" in full_text


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
