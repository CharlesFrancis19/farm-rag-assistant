"""Document chunking: split guide documents into overlapping chunks."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Chunk:
    """One retrievable piece of a guide document."""

    document: str  # source file name, e.g. "04-trough-and-water-checks.md"
    index: int  # position of this chunk within its document
    text: str

    @property
    def citation(self) -> str:
        return f"{self.document} (chunk {self.index + 1})"


def _split_sentences(paragraph: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", paragraph.strip())
    return [p for p in parts if p]


def chunk_text(
    text: str,
    max_chars: int = 700,
    overlap_chars: int = 120,
) -> list[str]:
    """Split *text* into chunks of at most ~max_chars with overlap.

    Splitting happens on paragraph and sentence boundaries so chunks stay
    readable. The last ``overlap_chars`` characters of each chunk are
    repeated at the start of the next chunk so context is not lost at
    chunk boundaries.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    units: list[str] = []
    for para in paragraphs:
        if para.startswith("#"):
            # Headings stay attached to the following paragraph.
            units.append(para)
        elif len(para) <= max_chars:
            units.append(para)
        else:
            units.extend(_split_sentences(para))

    chunks: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}\n\n{unit}".strip() if current else unit
        if len(candidate) <= max_chars or not current:
            current = candidate
        else:
            chunks.append(current)
            tail = current[-overlap_chars:] if overlap_chars > 0 else ""
            current = f"{tail}\n\n{unit}".strip() if tail else unit
    if current:
        chunks.append(current)
    return chunks


def chunk_document(document: str, text: str, **kwargs) -> list[Chunk]:
    """Chunk one document's text into :class:`Chunk` objects."""
    return [
        Chunk(document=document, index=i, text=t)
        for i, t in enumerate(chunk_text(text, **kwargs))
    ]
