"""Component level, retriever: code-only rank metrics against golden evidence.

Definitions (binary relevance; a chunk is relevant if it holds evidence):
- hit@k        any relevant chunk in the top k
- recall@k     fraction of evidence *quotes* found in the top k (chunking-independent;
               this is "contextual recall" computed exactly instead of by an LLM)
- precision@k  relevant chunks in the top k / k
- mrr          1 / rank of the first relevant chunk (0 if none in the retrieved list)
- ndcg@k       rank-discounted gain vs. the ideal ranking
- ap@k         average precision at k: rank-aware precision ("contextual precision")
- chars@k      characters in the top k (context cost)
- recall@Nc    evidence recall within the first N characters of results. Compares
               chunking strategies fairly: at a fixed k, bigger chunks win just by
               carrying more text per slot.

With evidence labels, recall@k is contextual recall and ap@k is contextual
precision, computed exactly instead of by an LLM. One difference from RAGAS:
RAGAS divides by the relevant chunks that *were* retrieved, so it only scores
ranking; ap@k divides by all relevant chunks (up to k), so misses also lower it.
"""
from math import log2
from statistics import mean

from rag_app.ingestion.chunking import chunk_documents
from rag_app.ingestion.loader import load_documents
from rag_app.retrieval.retriever import Retriever

from rag_eval.dataset import evidence_chunk_sets, fallback_query


def rank_metrics(retrieved: list[str], quote_sets: list[set[str]], ks=(1, 3, 5, 10),
                 lengths: list[int] | None = None, budgets=()) -> dict:
    relevant = set().union(*quote_sets) if quote_sets else set()
    first = next((i for i, c in enumerate(retrieved, 1) if c in relevant), None)
    out = {"mrr": 1.0 / first if first else 0.0}
    for k in ks:
        top = retrieved[:k]
        hits = [c in relevant for c in top]
        out[f"hit@{k}"] = float(any(hits))
        out[f"recall@{k}"] = mean(1.0 if qs & set(top) else 0.0 for qs in quote_sets) if quote_sets else 0.0
        out[f"precision@{k}"] = sum(hits) / k
        dcg = sum(1 / log2(i + 2) for i, h in enumerate(hits) if h)
        ideal = sum(1 / log2(i + 2) for i in range(min(len(relevant), k)))
        out[f"ndcg@{k}"] = dcg / ideal if ideal else 0.0
        found, total = 0, 0.0
        for i, h in enumerate(hits, 1):
            if h:
                found += 1
                total += found / i
        out[f"ap@{k}"] = total / min(len(relevant), k) if relevant else 0.0
        if lengths is not None:
            out[f"chars@{k}"] = sum(lengths[:k])
    for budget in budgets if lengths is not None else ():
        prefix, used = [], 0
        for chunk_id, n in zip(retrieved, lengths):
            if prefix and used + n > budget:
                break
            prefix.append(chunk_id)
            used += n
        out[f"recall@{budget}c"] = (mean(1.0 if qs & set(prefix) else 0.0 for qs in quote_sets)
                                    if quote_sets else 0.0)
    return out


def evaluate_retriever(retriever: Retriever, items: list[dict], docs: dict, query_fn, ks=(1, 3, 5, 10),
                       budgets=(2000, 4000), depth: int = 20) -> dict:
    """Per-item retrieval rows for golden items that have evidence."""
    rows = {}
    for item in items:
        if not item["evidence"]:
            continue
        quote_sets = evidence_chunk_sets(item, retriever.chunks, docs)
        query = query_fn(item)
        results = retriever.retrieve(query, top_k=max(max(ks), depth))
        retrieved = [sc.chunk.chunk_id for sc in results]
        rows[item["id"]] = {
            "query": query,
            "retrieved": retrieved[:max(ks)],
            "relevant": sorted(set().union(*quote_sets)),
            "lost_quotes": sum(1 for qs in quote_sets if not qs),
            **rank_metrics(retrieved, quote_sets, ks, [len(sc.chunk.text) for sc in results], budgets),
        }
    return rows


QUERY_VARIANTS = ("raw", "concat", "rewrite")


def query_variants(retriever: Retriever, items: list[dict], docs: dict, rewrite_fn, k: int = 5) -> dict:
    """Multi-turn items only: recall@k when the search query is the raw last
    message ("We're on Plus."), the user's turns joined together (no LLM), or
    the LLM rewrite. rewrite minus concat is what the rewriter is worth."""
    fns = {"raw": lambda it: it["question"], "concat": fallback_query, "rewrite": rewrite_fn}
    rows = {}
    for item in items:
        if not (item["conversation_history"] and item["evidence"]):
            continue
        quote_sets = evidence_chunk_sets(item, retriever.chunks, docs)
        rows[item["id"]] = {}
        for name in QUERY_VARIANTS:
            retrieved = [sc.chunk.chunk_id for sc in retriever.retrieve(fns[name](item), top_k=k)]
            rows[item["id"]][f"{name}.recall@{k}"] = rank_metrics(retrieved, quote_sets, ks=(k,))[f"recall@{k}"]
    return rows


SWEEP_CHUNKING = [("markdown", 1000, 0), ("markdown", 500, 0), ("fixed", 1000, 100), ("fixed", 500, 50)]
SWEEP_MODES = [("dense", False), ("bm25", False), ("hybrid", False), ("dense", True), ("hybrid", True)]
SWEEP_METRICS = ("hit@5", "recall@5", "chars@5", "recall@2000c", "recall@4000c", "mrr")


def sweep(kb_dir, items, docs, embedder, reranker, query_fn, candidate_k=20) -> list[dict]:
    """Every chunking x retrieval-mode x reranker combination; no LLM calls."""
    queries = {item["id"]: query_fn(item) for item in items if item["evidence"]}
    source_docs = load_documents(kb_dir, include_internal=False)
    rows = []
    for strategy, size, overlap in SWEEP_CHUNKING:
        chunks = chunk_documents(source_docs, strategy, size, overlap)
        vectors = embedder.embed_documents([c.embed_text for c in chunks])
        for mode, rerank in SWEEP_MODES:
            r = Retriever(chunks, vectors, embedder, mode=mode, candidate_k=candidate_k, top_k=10,
                          reranker=reranker if rerank else None)
            per_item = evaluate_retriever(r, items, docs, lambda it: queries[it["id"]])
            row = {"chunking": f"{strategy}-{size}" + (f"/{overlap}" if strategy == "fixed" else ""),
                   "chunks": len(chunks), "mode": mode + (" + rerank" if rerank else "")}
            for m in SWEEP_METRICS:
                row[m] = mean(v[m] for v in per_item.values())
            rows.append(row)
    return rows
