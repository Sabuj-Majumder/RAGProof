"""Vector search behind a small interface.

NumpyVectorStore does exact cosine search. For a few thousand chunks this
takes microseconds, is deterministic and has perfect recall, so an ANN index
would only add approximation error. Implement `VectorStore` with Qdrant,
pgvector or FAISS-HNSW when the corpus reaches ~100k chunks.
"""
from typing import Protocol

import numpy as np


class VectorStore(Protocol):
    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[int, float]]: ...


class NumpyVectorStore:
    def __init__(self, vectors: np.ndarray):
        if vectors.ndim != 2:
            raise ValueError("vectors must be a 2-D array")
        self._vectors = vectors.astype(np.float32)

    def __len__(self) -> int:
        return self._vectors.shape[0]

    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[int, float]]:
        scores = self._vectors @ query_vector.astype(np.float32)
        k = min(k, len(scores))
        if k <= 0:
            return []
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [(int(i), float(scores[i])) for i in top]
