"""Text embeddings behind a single interface.

Two implementations:

* :class:`SentenceTransformerEmbedder` - dense neural embeddings using
  ``all-MiniLM-L6-v2`` (used automatically when sentence-transformers is
  installed and the model can be loaded).
* :class:`TfidfEmbedder` - a dependency-light TF-IDF embedder built on
  NumPy. It always works offline and is the fallback when the neural
  model is unavailable.

Both return L2-normalised float32 vectors so cosine similarity is a dot
product.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Function words carry no topic signal; dropping them keeps short,
# plain-spoken questions ("How do I check the trough?") matched on the
# words that matter (check, trough) instead of on "how" and "do".
STOPWORDS = frozenset(
    "a an the is are was were do does did how what when where why which who "
    "i you he she it we they me him her us them my your his its our their "
    "to of in on for with at by from and or but if then so can could should "
    "would will shall may might be been being have has had not no about "
    "into over under after before out up down much many more most".split()
)


def tokenize(text: str) -> list[str]:
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in STOPWORDS]


class BaseEmbedder:
    """Common interface for embedders."""

    name = "base"

    def fit(self, texts: list[str]) -> None:
        """Fit any corpus statistics (no-op for pretrained models)."""

    def embed(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError


class TfidfEmbedder(BaseEmbedder):
    """TF-IDF embeddings with sublinear term frequency."""

    name = "tfidf"

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._idf: np.ndarray | None = None

    def fit(self, texts: list[str]) -> None:
        df: Counter[str] = Counter()
        for text in texts:
            df.update(set(tokenize(text)))
        self._vocab = {tok: i for i, tok in enumerate(sorted(df))}
        n = max(len(texts), 1)
        self._idf = np.array(
            [math.log((1 + n) / (1 + df[tok])) + 1.0 for tok in self._vocab],
            dtype=np.float32,
        )

    def embed(self, texts: list[str]) -> np.ndarray:
        if self._idf is None:
            self.fit(texts)
        assert self._idf is not None
        out = np.zeros((len(texts), len(self._vocab)), dtype=np.float32)
        for row, text in enumerate(texts):
            counts = Counter(tok for tok in tokenize(text) if tok in self._vocab)
            for tok, count in counts.items():
                tf = 1.0 + math.log(count)
                out[row, self._vocab[tok]] = tf * self._idf[self._vocab[tok]]
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


class SentenceTransformerEmbedder(BaseEmbedder):
    """Neural embeddings via sentence-transformers, when available."""

    name = "sentence-transformers"

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(
            texts, convert_to_numpy=True, normalize_embeddings=True
        )
        return vectors.astype(np.float32)


def get_embedder() -> BaseEmbedder:
    """Auto-select: neural embeddings if usable, else the TF-IDF fallback.

    Set FARM_RAG_EMBEDDER=tfidf to force the offline path.
    """
    forced = os.environ.get("FARM_RAG_EMBEDDER", "").lower()
    if forced == "tfidf":
        return TfidfEmbedder()
    try:
        return SentenceTransformerEmbedder()
    except Exception:
        return TfidfEmbedder()
