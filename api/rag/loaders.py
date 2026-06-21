"""Reading documents from the filesystem.

Utilities to load plain text / markdown and PDFs. Text files are read as a
single string; PDFs are read page by page so the page number can be preserved
in the chunk metadata and surfaced as a citation.
"""

from __future__ import annotations

from pathlib import Path

_TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".rst"}
_PDF_SUFFIXES = {".pdf"}
SUPPORTED_SUFFIXES = _TEXT_SUFFIXES | _PDF_SUFFIXES


def load_file(path: str | Path) -> tuple[str, str]:
    """Read a text file. Returns `(content, source)`."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    return text, str(p)


def load_pdf_pages(path: str | Path) -> list[tuple[int, str]]:
    """Read a PDF page by page. Returns a list of `(page_number, text)`.

    Page numbers are 1-based so they match what a human sees in the document.
    """
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return [(i, page.extract_text() or "") for i, page in enumerate(reader.pages, start=1)]


def iter_source_files(directory: str | Path):
    """Iterate recursively over the supported documents under `directory`."""
    base = Path(directory)
    for p in sorted(base.rglob("*")):
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES:
            yield p
