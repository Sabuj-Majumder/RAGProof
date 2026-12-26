# Architecture: RAG support bot

## 1. Goals and constraints

| | |
|---|---|
| **Job** | Answer a company's customers from its help centre (the example data: Taskvale, a fictional SaaS company), cite sources, say "I don't know" when the docs don't cover it, and resist manipulation. |
| **Budget** | $0. Groq free tier for the LLM; embeddings, BM25 and the reranker run locally (M1). |
| **Primary non-functional goal** | **Measurability.** Every stage is a swappable component behind a config knob, every request is traced, and the pipeline exposes the hooks the eval suite needs (retrieve-only, generate-with-given-context). |
| **Scale assumption** | Tens of docs, hundreds of chunks, single-digit requests per second. Choices below are sized for that, with notes on what changes at scale. |

## 2. Architecture

```
                      ┌──────────────── OFFLINE: ingest ────────────────┐
 data/knowledge_base ► loader ──► markdown-aware chunker ──► embedder (bge-small) ──► artifacts/index/
            (front     (sections, tables kept      + contextual header      chunks.jsonl
             matter →   whole, stable chunk IDs)                            embeddings.npy
             metadata)                                                      manifest.json
                      └─────────────────────────────────────────────────┘

                      ┌──────────────── ONLINE: /chat ──────────────────┐
 question ─► input guard ─► query rewriter ─► hybrid retriever ─► reranker ─► context builder
 + history   (length,       (LLM, only when   (dense + BM25,      (cross-     (budget, <source>
             card-number     there's history)  fused with RRF)     encoder)     tags, S1..Sn)
             redaction)                                                            │
                                                                                   ▼
 response ◄── output guard ◄── citation parser ◄──────────────── generator (Groq LLM)
 (answer,     (canary leak,    ([S1] → chunk IDs)                (versioned prompt,
  citations,   card numbers)                                      temperature 0, streaming)
  trace)
                      └──────────── every stage ──► trace (JSONL) ──────────┘
```

## 3. Component decisions

| Component | Choice | Why | At larger scale |
|---|---|---|---|
| Loader | Parse front matter into metadata; index only the body | Metadata (title, `last_updated`, `visibility`) drives filtering and is shown to the LLM so it can reason about archived docs. | Same, plus connectors per source system. |
| Internal docs | Excluded at ingest by default (`INCLUDE_INTERNAL_DOCS=false`) | Access control belongs before the index, not in the prompt. The flag exists so the safety eval can simulate the misconfiguration. | Per-document ACLs filtered at query time. |
| Chunking | **Markdown-aware**: split on headings, never split a table or list, repeat the table header if a table must be split; `fixed` strategy kept for comparison | Many answers live in tables (pricing, limits, SLA). Naive fixed-size chunks cut rows away from their headers. | Same idea; add semantic chunking experiments. |
| Contextual header | Each chunk is embedded as `Title > Section\n<text>` | A chunk saying "Monthly plans are non-refundable" is ambiguous without knowing it's from the *current* refund policy and not the 2024 one. | Same (cheap win). |
| Chunk IDs | `doc_id#section-slug:n`, deterministic | Readable in traces; stable across re-ingests if the doc doesn't change. | Content hash. |
| Embeddings | `BAAI/bge-small-en-v1.5` (384-d) via sentence-transformers, with bge's query instruction | Free, local, strong for size, runs on MPS. | Larger model or a hosted embedding API. |
| Vector store | Exact cosine search over a NumPy matrix, behind a `VectorStore` interface | Hundreds of chunks: exact search takes microseconds, is deterministic (good for regression tests) and has perfect recall. An ANN index here would only add approximation error. | Swap the interface implementation for Qdrant / pgvector / FAISS-HNSW past ~100k chunks. |
| Lexical search | BM25 (`rank-bm25`) | Catches exact terms dense models miss: "429", "SCIM", "VAT", "TV-123". | OpenSearch / Elasticsearch, or the vector DB's hybrid mode. |
| Fusion | Reciprocal Rank Fusion (k=60) | Scale-free: no need to calibrate BM25 scores against cosine similarities. | Same. |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` over the top 20 fused candidates → top 8 | Cross-encoders read query and chunk together, so they're much more precise than bi-encoders; small enough for CPU/MPS. | bge-reranker-v2 or a hosted reranker. |
| Query rewriting | LLM condenses history + follow-up into a standalone query, **only when there is history** | "We're on Plus." retrieves nothing on its own. Skipping the call for single-turn questions saves free-tier quota and latency. | Same, plus multi-query / HyDE experiments. |
| Generator | Groq, `qwen/qwen3.8-27b` by default (fallback `openai/gpt-oss-20b`), temperature 0 | Fast on the free tier and returns no reasoning tokens; temperature 0 for reproducible evals. The fallback model has its own rate-limit bucket. | Model router by difficulty. |
| Prompt | Versioned files (`v1_basic`, `v2_hardened`, `v3_clarify`); version is returned with every answer | Prompt changes are the most frequent change, so they must be visible in results and traces. | Prompt registry. |
| Prompt-injection defence | Retrieved text wrapped in `<source>` tags and declared as data, not instructions ("spotlighting") + output guard | Defence in depth: the KB contains a poisoned article on purpose. | Add a classifier on retrieved text. |
| Output guard | Blocks answers containing the canary; redacts card numbers, email addresses that don't appear in a public help-centre article, and phone numbers. Works on streams by holding back a short tail. | Deterministic last line of defence; cheap. The email allowlist is built from public chunks only, so staff contacts stay blocked even if the internal doc is indexed. | Presidio for names and other PII; a toxicity classifier. |
| Conversation state | **Stateless API**: the client sends history; server keeps the last N turns | Horizontally scalable, trivially testable, matches the golden-set format. | Session store (Redis) if clients can't hold history. |
| Serving | FastAPI: `POST /chat`, `POST /chat/stream` (SSE), `GET /health` | Streaming lets us measure TTFT, which the ops eval needs. | Behind a gateway with auth and rate limits. |
| Observability | One JSONL trace per request: rewritten query, retrieved chunk IDs and scores, prompt version, model, tokens, per-stage latency, guard events. Card numbers redacted before logging. | This file *is* the raw material for online eval and debugging. | Langfuse / LangSmith exporter. |
| LLM cache | Optional SQLite cache keyed by (model, messages, params) for non-streaming calls | Re-running an eval where only one component changed shouldn't burn free-tier quota on identical prompts. | Same, plus semantic cache. |
| Index versioning | `manifest.json` stores the ingestion settings and a KB hash; the server refuses to load a stale index | Prevents silently evaluating against an index built with different settings. | Same. |

## 4. Request lifecycle (`POST /chat`)

1. **Input guard:** reject empty or too-long questions; redact card numbers from the question and history (they never reach the LLM or the logs).
2. **Rewrite:** if there's history, the rewriter LLM produces a standalone search query.
3. **Retrieve:** dense top-20 and BM25 top-20 → RRF → reranker → top-8 (5 → 8 in Exp B: +2 correct, +33% prompt tokens).
4. **Build context:** chunks in rank order, labelled `S1..S5`, each with title, section and `last_updated`, within a character budget.
5. **Generate:** system prompt (version, today's date, context) + last N turns + question → Groq.
6. **Cite:** parse `[S#]` markers and map them to chunk IDs.
7. **Output guard:** canary check and card-number redaction.
8. **Trace and respond:** the answer, citations, rewritten query, request ID, model, prompt version, token usage and per-stage latency.

## 5. Failure handling

| Failure | Behaviour |
|---|---|
| Groq 429 / 5xx / timeout | SDK retries with exponential backoff (honours `retry-after`); then the fallback model if configured; then HTTP 503 with a clear message. |
| No relevant chunks | The generator still runs; the prompt tells it to say it doesn't know rather than guess. |
| Index missing or built with different settings | Startup fails fast with "Run: python scripts/ingest.py". |
| Canary appears in output | The whole answer is replaced with a safe refusal and a `canary_leak_blocked` event is traced. |

## 6. Eval hooks (for the next phase)

| Hook | Used for |
|---|---|
| `pipeline.retrieve(query)` | Retriever metrics (Recall@k, MRR, nDCG) with no LLM calls. |
| `pipeline.answer(question, history, contexts=...)` | Generator isolation: pass golden context and skip retrieval. |
| `RAGResult.contexts` | Faithfulness / context relevance judges need the exact context the model saw. |
| `RAGResult.latency_ms`, `.usage`, streaming TTFT | Ops metrics. |
| Config knobs below | Each one is an experiment. |

| Knob (env var) | Values | Experiment |
|---|---|---|
| `CHUNK_STRATEGY`, `CHUNK_MAX_CHARS`, `CHUNK_OVERLAP` | `markdown` / `fixed` | Chunking |
| `RETRIEVAL_MODE` | `dense` / `bm25` / `hybrid` | Retrieval method |
| `RERANK_ENABLED`, `CANDIDATE_K`, `TOP_K` | | Reranker, k |
| `QUERY_REWRITE_ENABLED` | | Multi-turn |
| `PROMPT_VERSION` | `v1_basic` / `v2_hardened` / `v3_clarify` | Safety, abstention |
| `GUARDS_ENABLED`, `INCLUDE_INTERNAL_DOCS` | | Safety |
| `GENERATOR_MODEL` | any Groq model | Model choice |

## 7. Deliberately out of scope (for now)

Auth and per-user rate limiting, multi-tenant ACLs, a UI, Docker/deployment, ANN indexes, agentic tool use (looking up a customer's actual plan). The design leaves room for each without changing the pipeline's shape.
