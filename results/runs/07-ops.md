# Ops report: 2026-11-14T22:58:41

Generator `qwen/qwen3.8-27b`, retrieval `hybrid` + rerank. 20 streamed requests, one at a time, 15.0 s apart, no cache. Single-user latency, not latency under load.

| Stage (ms) | n | p50 | p95 | max |
|---|---|---|---|---|
| retrieve | 20 | 427.80 | 537.84 | 623.62 |
| rerank | 20 | 111.32 | 163.98 | 213.10 |
| ttft | 20 | 233.50 | 300.13 | 320.32 |
| generate | 20 | 348.42 | 653.95 | 1193.29 |
| total | 20 | 902.61 | 1372.25 | 1403.68 |

| Error rate | Prompt tokens / query | Completion tokens / query |
|---|---|---|
| 0.00 | 894.50 | 81.90 |

`ttft` is time to first token, counted from the start of generation; time to first token for the user is roughly rewrite + retrieve + rerank + ttft.
