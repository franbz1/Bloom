"""Lightweight enrichment for ingested chunks: section headings + topic tags.

The test brief asks ingestion to store a `section_heading` and to tag chunks
with topics (password, lockout, mfa, remember_me, username). Both are derived
here with simple, dependency-free heuristics so they travel in the chunk
metadata and can be used for filtering or display.
"""

from __future__ import annotations

import re

# A section heading looks like "1. Password Rules": a number, then a short
# Title-Case phrase with no sentence punctuation. The length/“no period” guards
# keep numbered list items ("1. On the sign-in page choose ...") from matching.
_HEADING_RE = re.compile(r"^\s*(\d+\.\s+[A-Z][^.\n]{2,46})\s*$", re.MULTILINE)

# Topic -> trigger substrings (lowercased match against the chunk text).
_TAG_KEYWORDS: dict[str, tuple[str, ...]] = {
    "password": ("password", "passphrase"),
    "lockout": ("lock", "locked", "lockout", "unlock", "suspend"),
    "mfa": ("verification code", "authenticator", "one-time", "multi-factor", "mfa", "2fa"),
    "remember_me": ("remember this device", "remember me", "remember-me", "trusted device"),
    "username": ("username",),
}


def detect_headings(text: str) -> list[tuple[int, str]]:
    """Return `(char_offset, heading)` pairs found in `text`, in order."""
    return [(m.start(1), m.group(1).strip()) for m in _HEADING_RE.finditer(text)]


def section_heading_for(headings: list[tuple[int, str]], offset: int | None) -> str | None:
    """The most recent heading at or before `offset` (None if none precedes it)."""
    if offset is None:
        return None
    current: str | None = None
    for pos, heading in headings:
        if pos <= offset:
            current = heading
        else:
            break
    return current


def topic_tags(text: str) -> list[str]:
    """Topic tags whose keywords appear in `text` (stable order)."""
    low = text.lower()
    return [tag for tag, keywords in _TAG_KEYWORDS.items() if any(k in low for k in keywords)]
