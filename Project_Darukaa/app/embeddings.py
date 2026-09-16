"""
Embedding backends.

Groq does NOT expose an embeddings endpoint, so embeddings are computed
locally.  Two interchangeable backends:

  * LocalEmbedder  — sentence-transformers (all-MiniLM-L6-v2, 384-d).
                     Downloads ~90 MB once, then runs on CPU.  Default.
  * HashEmbedder   — deterministic hashing-trick embedder.  No download, no
                     internet, no torch.  Used in CI/tests and as an offline
                     fallback.  Retrieval quality is lower but the pipeline is
                     fully exercised.

Both return L2-normalised float32 vectors of `settings.embedding_dim`, so
cosine similarity reduces to a dot product.
"""
from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from typing import Protocol

import numpy as np

from app.config import settings

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    """Minimal interface every embedding backend satisfies."""

    dim: int

    def encode(self, texts: list[str]) -> np.ndarray:  # (n, dim) float32
        ...


def _normalise(matrix: np.ndarray) -> np.ndarray:
    """L2-normalise each row so dot product == cosine similarity."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class HashEmbedder:
    """Hashing-trick embedder: no model download required.

    Each token is hashed into `dim` buckets with a signed contribution, then
    the vector is L2-normalised.  Deterministic, fast, dependency-free.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in _TOKEN_RE.findall(text.lower()):
                digest = hashlib.md5(token.encode()).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                out[row, bucket] += sign
                # Add a bigram-ish second bucket to reduce collisions.
                bucket2 = int.from_bytes(digest[5:9], "little") % self.dim
                out[row, bucket2] += sign * 0.5
        return _normalise(out)


class LocalEmbedder:
    """sentence-transformers wrapper (lazy import so tests need no torch)."""

    def __init__(self, model_name: str, dim: int) -> None:
        from sentence_transformers import SentenceTransformer  # lazy

        self._model = SentenceTransformer(model_name)
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vectors, dtype=np.float32)


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    """Return the configured embedder, loading the model at most once.

    Falls back to HashEmbedder if sentence-transformers cannot be loaded (no
    internet, no torch) so the application never hard-fails on startup.
    """
    if settings.embedding_backend == "hash":
        return HashEmbedder(settings.embedding_dim)
    try:
        return LocalEmbedder(settings.embedding_model, settings.embedding_dim)
    except Exception as exc:  # pragma: no cover - environment dependent
        print(
            f"[embeddings] Could not load '{settings.embedding_model}' ({exc}). "
            "Falling back to HashEmbedder."
        )
        return HashEmbedder(settings.embedding_dim)


# --- Serialisation helpers for the SQLite path -----------------------------
def vector_to_bytes(vector: np.ndarray) -> bytes:
    """Pack a float32 vector into raw bytes for a SQLite BLOB column."""
    return np.asarray(vector, dtype=np.float32).tobytes()


def bytes_to_vector(blob: bytes) -> np.ndarray:
    """Unpack a SQLite BLOB back into a float32 vector."""
    return np.frombuffer(blob, dtype=np.float32)


def encode_one(text: str) -> np.ndarray:
    """Convenience: embed a single string."""
    return get_embedder().encode([text])[0]
