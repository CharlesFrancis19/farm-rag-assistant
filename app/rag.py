"""The RAG pipeline: chunk -> embed -> store -> retrieve -> cited answer.

Default mode is extractive: the assistant retrieves the top chunks for a
question, picks the sentences that best match it, and returns them with
their citations. No API key and no internet are needed, and no sentence
is ever invented — every line in an answer comes from a guide document.

Optional generative mode: set FARM_RAG_LLM=openai or anthropic plus the
matching API key, and a model writes the answer using only the retrieved
passages. Any failure falls back to extractive mode automatically.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from .chunking import Chunk, chunk_document
from .embeddings import BaseEmbedder, get_embedder, tokenize
from .knowledge import document_title, load_documents
from .store import get_store


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float


@dataclass
class Answer:
    question: str
    text: str
    citations: list[str] = field(default_factory=list)
    mode: str = "extractive"
    retrieved: list[RetrievedChunk] = field(default_factory=list)


def _sentences(text: str) -> list[str]:
    clean = re.sub(r"^#.*$", "", text, flags=re.MULTILINE)
    parts = re.split(r"(?<=[.!?])\s+", clean.replace("\n", " "))
    return [p.strip() for p in parts if len(p.strip()) > 25]


class FarmRAG:
    """Retrieval over the farm guides with cited, grounded answers."""

    def __init__(self, embedder: BaseEmbedder | None = None) -> None:
        self.embedder = embedder or get_embedder()
        self.store = get_store()
        self.chunks: list[Chunk] = []
        self.titles: dict[str, str] = {}
        self._build()

    def _build(self) -> None:
        docs = load_documents()
        for name, text in docs:
            self.titles[name] = document_title(text, name)
            self.chunks.extend(chunk_document(name, text))
        texts = [c.text for c in self.chunks]
        self.embedder.fit(texts)
        self.store.add(self.embedder.embed(texts))

    # -- retrieval -----------------------------------------------------
    def retrieve(self, question: str, k: int = 4) -> list[RetrievedChunk]:
        query_vec = self.embedder.embed([question])[0]
        hits = self.store.search(query_vec, k)
        return [
            RetrievedChunk(chunk=self.chunks[i], score=score) for i, score in hits
        ]

    # -- answering -----------------------------------------------------
    def ask(self, question: str, k: int = 4) -> Answer:
        retrieved = self.retrieve(question, k=k)
        if not retrieved:
            return Answer(
                question=question,
                text="I don't have that in the guides yet.",
                mode=self.embedder.name,
                retrieved=[],
            )
        generated = self._try_generate(question, retrieved)
        if generated is not None:
            citations = sorted({r.chunk.citation for r in retrieved})
            return Answer(
                question=question,
                text=generated,
                citations=citations,
                mode="generative",
                retrieved=retrieved,
            )
        return self._extractive_answer(question, retrieved)

    def _extractive_answer(self, question: str, retrieved: list[RetrievedChunk]) -> Answer:
        q_tokens = set(tokenize(question))
        scored: list[tuple[float, str, str]] = []
        for hit in retrieved:
            for sentence in _sentences(hit.chunk.text):
                overlap = len(q_tokens & set(tokenize(sentence)))
                scored.append((hit.score + 0.05 * overlap, sentence, hit.chunk.citation))
        scored.sort(key=lambda item: -item[0])

        picked: list[str] = []
        citations: list[str] = []
        for _, sentence, citation in scored:
            if sentence in picked:
                continue
            picked.append(f"{sentence} [{citation}]")
            if citation not in citations:
                citations.append(citation)
            if len(picked) >= 4:
                break
        return Answer(
            question=question,
            text=" ".join(picked),
            citations=citations,
            mode=f"extractive ({self.embedder.name} + {self.store.name})",
            retrieved=retrieved,
        )

    def _try_generate(self, question: str, retrieved: list[RetrievedChunk]) -> str | None:
        try:
            from .llm import generate_answer

            return generate_answer(question, retrieved)
        except Exception:
            return None
