import numpy as np

from rag_app.retrieval.bm25 import BM25Index
from rag_app.retrieval.fusion import reciprocal_rank_fusion
from rag_app.retrieval.retriever import Retriever
from rag_app.retrieval.vector_store import NumpyVectorStore

from helpers import HashEmbedder


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]], k=60)
    assert fused[0][0] == 1                       # ranks 1 and 2
    assert {i for i, _ in fused} == {1, 2, 3, 4}
    assert abs(fused[0][1] - (1 / 61 + 1 / 62)) < 1e-12


def test_numpy_store_exact_top_k():
    vecs = np.eye(4, dtype=np.float32)
    hits = NumpyVectorStore(vecs).search(np.array([0, 0.9, 0.1, 0], dtype=np.float32), 2)
    assert [i for i, _ in hits] == [1, 2]


def test_bm25_matches_exact_codes():
    index = BM25Index(["returns HTTP 429 Too Many Requests", "pricing for plans", "SCIM provisioning"])
    assert index.search("what does 429 mean", 3)[0][0] == 0
    assert index.search("the and of", 3) == []


def test_retriever_modes(chunks):
    embedder = HashEmbedder()
    vectors = embedder.embed_documents([c.embed_text for c in chunks])
    for mode in ("dense", "bm25", "hybrid"):
        r = Retriever(chunks, vectors, embedder, mode=mode, top_k=3)
        results, timings = r.retrieve_timed("HTTP 429 Too Many Requests Retry-After")
        assert len(results) == 3, mode
        assert results[0].chunk.doc_id == "developers/api-and-webhooks", mode
        assert "retrieve" in timings


def test_reranker_scores_recorded(retriever):
    results = retriever.retrieve("SAML single sign-on identity providers Okta")
    assert all("rerank" in r.scores for r in results)
    assert results[0].chunk.doc_id == "account/sso-and-scim"
