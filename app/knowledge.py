"""Load the guide documents from the knowledge_base folder."""

from __future__ import annotations

from pathlib import Path

KB_DIR = Path(__file__).resolve().parent.parent / "knowledge_base"


def load_documents(kb_dir: Path | None = None) -> list[tuple[str, str]]:
    """Return (file name, text) pairs for every guide, sorted by name."""
    folder = kb_dir or KB_DIR
    docs = []
    for path in sorted(folder.glob("*.md")):
        docs.append((path.name, path.read_text(encoding="utf-8")))
    return docs


def document_title(text: str, fallback: str) -> str:
    """The first markdown heading of a document, used as its plain title."""
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("#"):
            return line.lstrip("#").strip()
    return fallback
