"""Hybrid retriever: dense + BM25 -> RRF -> optional cross-encoder rerank -> top-k."""
import time

import numpy as np

from rag_app.retrieval.bm25 import BM25Index
from rag_app.retrieval.embeddings import Embedder
from rag_app.retrieval.fusion import reciprocal_rank_fusion
from rag_app.retrieval.reranker import Reranker
from rag_app.retrieval.vector_store import NumpyVectorStore, VectorStore
from rag_app.schemas import Chunk, ScoredChunk

MODES = ("dense", "bm25", "hybrid")


class Retriever:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder: Embedder, *,
                 mode: str = "hybrid", candidate_k: int = 20, top_k: int = 5, rrf_k: int = 60,
                 reranker: Reranker | None = None, store: VectorStore | None = None):
        if mode not in MODES:
            raise ValueError(f"retrieval mode must be one of {MODES}")
        self.chunks = chunks
        self.embedder = embedder
        self.mode = mode
        self.candidate_k = candidate_k
        self.top_k = top_k
        self.rrf_k = rrf_k
        self.reranker = reranker
        self.store = store or NumpyVectorStore(vectors)
        self.bm25 = BM25Index([c.embed_text for c in chunks])

    def retrieve(self, query: str, top_k: int | None = None) -> list[ScoredChunk]:
        return self.retrieve_timed(query, top_k)[0]

    def retrieve_timed(self, query: str, top_k: int | None = None) -> tuple[list[ScoredChunk], dict]:
        """Return (top chunks, {"retrieve": ms, "rerank": ms}). Stateless, so thread-safe."""
        top_k = top_k or self.top_k
        timings: dict[str, float] = {}
        t0 = time.perf_counter()

        details: dict[int, dict] = {}
        dense, lexical = [], []
        if self.mode in ("dense", "hybrid"):
            dense = self.store.search(self.embedder.embed_query(query), self.candidate_k)
            for rank, (i, score) in enumerate(dense, 1):
                details.setdefault(i, {}).update(dense_rank=rank, dense=score)
        if self.mode in ("bm25", "hybrid"):
            lexical = self.bm25.search(query, self.candidate_k)
            for rank, (i, score) in enumerate(lexical, 1):
                details.setdefault(i, {}).update(bm25_rank=rank, bm25=score)

        if self.mode == "hybrid":
            fused = reciprocal_rank_fusion([[i for i, _ in dense], [i for i, _ in lexical]], self.rrf_k)
            for i, score in fused:
                details[i]["rrf"] = score
        else:
            fused = dense or lexical
        candidates = fused[: self.candidate_k]
        timings["retrieve"] = _ms(t0)

        if self.reranker and candidates:
            t1 = time.perf_counter()
            rerank_scores = self.reranker.score(query, [self.chunks[i].embed_text for i, _ in candidates])
            for (i, _), score in zip(candidates, rerank_scores):
                details[i]["rerank"] = score
            candidates = sorted(zip([i for i, _ in candidates], rerank_scores), key=lambda x: -x[1])
            timings["rerank"] = _ms(t1)

        results = [ScoredChunk(chunk=self.chunks[i], score=float(score), scores=details[i])
                   for i, score in candidates[:top_k]]
        return results, timings


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)
