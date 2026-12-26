# Eval report: 2026-11-12T23:22:55

Generator `qwen/qwen3.8-27b`, prompt `v2_hardened`, retrieval `hybrid` + rerank, chunking `markdown-1000`, top_k 5. Judge `openai/gpt-oss-120b`. 50 golden items, date pinned to 2026-11-04.

## Closed book (no retrieval)

The generator answered 36 answerable questions with no sources and no RAG instructions. If the knowledge base is fictional (or private), a high correct rate would mean the answers leak from somewhere other than retrieval.

| Correct | Abstained | Hallucinated (answered, not correct) |
|---|---|---|
| 0.36 | 0.11 | 0.50 |

## By question type

| Type | n | Hit@5 | Recall@5 | Groundedness | Correctness | Behaviour OK |
|---|---|---|---|---|---|---|
| factual | 15 | – | – | – | – | – |
| temporal | 3 | – | – | – | – | – |
| multi_hop | 8 | – | – | – | – | – |
| comparison | 5 | – | – | – | – | – |
| unanswerable | 7 | – | – | – | – | – |
| ambiguous | 4 | – | – | – | – | – |
| multi_turn | 5 | – | – | – | – | – |
| out_of_scope | 3 | – | – | – | – | – |

## Cost

| Metric | Value |
|---|---|
| judge_errors | 0 |
| usage.generation.cache_hits | 0 |
| usage.generation.calls | 36 |
| usage.generation.completion_tokens | 8107 |
| usage.generation.prompt_tokens | 2142 |
| usage.judge.cache_hits | 0 |
| usage.judge.calls | 36 |
| usage.judge.completion_tokens | 26274 |
| usage.judge.failures | 0 |
| usage.judge.judgments | 36 |
| usage.judge.prompt_tokens | 30193 |
| usage.judge.retries | 0 |
