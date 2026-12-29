"""Vector store: FAISS when installed, else a NumPy cosine store.

All vectors are L2-normalised before they are added, so inner product
equals cosine similarity in both backends.
"""

from __future__ import annotations

import numpy as np


class NumpyStore:
    """In-memory cosine-similarity store (always available)."""

    name = "numpy"

    def __init__(self) -> None:
        self._vectors: np.ndarray | None = None

    def add(self, vectors: np.ndarray) -> None:
        self._vectors = vectors.astype(np.float32)

    def search(self, query: np.ndarray, k: int) -> list[tuple[int, float]]:
        if self._vectors is None or len(self._vectors) == 0:
            return []
        scores = self._vectors @ query.astype(np.float32)
        k = min(k, len(self._vectors))
        order = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in order]


class FaissStore:
    """FAISS inner-product index over normalised vectors."""

    name = "faiss"

    def __init__(self) -> None:
        import faiss

        self._faiss = faiss
        self._index = None
        self._count = 0

    def add(self, vectors: np.ndarray) -> None:
        vectors = vectors.astype(np.float32)
        self._index = self._faiss.IndexFlatIP(vectors.shape[1])
        self._index.add(vectors)
        self._count = len(vectors)

    def search(self, query: np.ndarray, k: int) -> list[tuple[int, float]]:
        if self._index is None or self._count == 0:
            return []
        k = min(k, self._count)
        scores, indices = self._index.search(
            query.astype(np.float32).reshape(1, -1), k
        )
        return [
            (int(idx), float(score))
            for idx, score in zip(indices[0], scores[0])
            if idx >= 0
        ]


def get_store():
    """Auto-select: FAISS if installed, else the NumPy store."""
    try:
        return FaissStore()
    except Exception:
        return NumpyStore()
