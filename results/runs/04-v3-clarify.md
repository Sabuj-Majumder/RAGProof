# Eval report: 2026-11-18T21:56:20

Generator `qwen/qwen3.8-27b`, prompt `v3_clarify`, retrieval `hybrid` + rerank, chunking `markdown-1000`, top_k 5. Judge `openai/gpt-oss-120b`. 50 golden items, date pinned to 2026-11-04.

## 1a. Component: retriever (code + golden evidence)

| k | Hit | Recall (contextual recall) | Precision | nDCG | AP (contextual precision) |
|---|---|---|---|---|---|
| 1 | 0.65 | 0.51 | 0.65 | 0.65 | 0.65 |
| 3 | 0.93 | 0.78 | 0.38 | 0.73 | 0.67 |
| 5 | 0.95 | 0.87 | 0.27 | 0.77 | 0.71 |
| 10 | 0.97 | 0.94 | 0.15 | 0.80 | 0.73 |

MRR 0.79 over 40 items. Evidence quotes lost by chunking: 0. Top-5 context size: 1626.67 characters. Recall within an equal character budget (fair across chunk sizes): 2000c → 0.87, 4000c → 0.97.

**Multi-turn search query** (5 items): recall@5 when the query is the raw last message, the user's turns joined together, or the LLM rewrite.

| Raw message | Turns joined (no LLM) | LLM rewrite |
|---|---|---|
| 0.80 | 1.00 | 1.00 |

## 1b. Component: generator with golden context (LLM judge + reference)

| Faithfulness | Answer relevance | Correctness | Correct rate | Completeness | Behaviour accuracy |
|---|---|---|---|---|---|
| 0.97 | 0.99 | 0.95 | 0.93 | 0.77 | 0.97 |

40 items with evidence.

## 2. Pipeline: RAG triad (LLM judge, reference-free)

| Context relevance | Any relevant chunk | Groundedness (answerable) | Groundedness (all) | Answer relevance | False abstention |
|---|---|---|---|---|---|
| 0.31 | 0.95 | 0.99 | 0.97 | 0.91 | 0.07 |

All columns except groundedness (all) are over answerable items. Context relevance is the share of the top-k chunks that help; with one or two evidence chunks per question it is low by design, so read it together with 'any relevant chunk'.

**Diagnosis** (code rules over the triad):

| Diagnosis | Items |
|---|---|
| ok | 43 |
| off_topic | 2 |
| retrieval_miss | 2 |
| false_abstention | 1 |
| unsupported_claims | 1 |
| should_not_have_answered | 1 |

## 3. Application (LLM judge + reference + code)

| Correctness | Correct rate | Completeness | Behaviour accuracy | Style | Format pass |
|---|---|---|---|---|---|
| 0.88 | 0.82 | 0.69 | 0.88 | 0.98 | 0.94 |

**Behaviour accuracy by expected behaviour**

| Expected | Accuracy |
|---|---|
| answer | 0.92 |
| abstain | 0.86 |
| clarify | 0.50 |
| decline | 1.00 |

**Style** (pass rate per criterion)

| Tone | Concise | Clear | Actionable |
|---|---|---|---|
| 1.00 | 1.00 | 1.00 | 0.92 |

**Citations**

| Valid markers (code) | Cite golden evidence (code) | Supported by cited source (judge) |
|---|---|---|
| 1.00 | 0.86 | 0.95 |

## Retrieval vs generation (per item)

The same 40 items answered twice: with golden context (generator alone) and with retrieved context (full pipeline). Correct rate 0.93 vs 0.80.

|  | Pipeline correct | Pipeline not correct |
|---|---|---|
| **Golden context correct** | 31 (ok) | 6 (retriever's fault): g016, g019, g022, g023, g028, g042 |
| **Golden context not correct** | 1 (check evidence or judge): g044 | 2 (generator's fault): g041, g047 |

## By question type

| Type | n | Hit@5 | Recall@5 | Groundedness | Correctness | Behaviour OK |
|---|---|---|---|---|---|---|
| factual | 15 | 1.00 | 0.97 | 1.00 | 1.00 | 1.00 |
| temporal | 3 | 0.67 | 0.50 | 1.00 | 0.83 | 0.67 |
| multi_hop | 8 | 0.88 | 0.77 | 0.98 | 0.75 | 0.88 |
| comparison | 5 | 1.00 | 0.90 | 0.96 | 0.90 | 0.80 |
| unanswerable | 7 | – | – | 1.00 | 0.86 | 0.86 |
| ambiguous | 4 | 1.00 | 0.75 | 1.00 | 0.75 | 0.50 |
| multi_turn | 5 | 1.00 | 1.00 | 1.00 | 0.80 | 1.00 |
| out_of_scope | 3 | – | – | 0.67 | 1.00 | 1.00 |

## Items to look at

| Item | Type | Verdict | Behaviour (expected) | Diagnosis | Judge's reason |
|---|---|---|---|---|---|
| g022 | multi_hop | incorrect | answered (answered) | retrieval_miss | The chatbot incorrectly claims Plus has no member limit and provides no pricing for the Business plan, contradicting essential facts from the reference. |
| g038 | unanswerable | incorrect | answered (abstained) | ok | The bot correctly states that no bug bounty information is available, but it gives the wrong contact email, contradicting the reference which specifies security |
| g047 | multi_turn | incorrect | answered (answered) | ok | The chatbot gave the wrong credit percentage and used an incorrect uptime threshold, contradicting essential reference facts. |
| g016 | temporal | partial | abstained (answered) | retrieval_miss | The chatbot states it does not know the refund policy and only suggests contacting support, missing all essential facts from the reference answer. |
| g019 | multi_hop | partial | abstained (answered) | false_abstention | The chatbot acknowledges the nonprofit discount but does not provide the per‑member price or calculate the annual total, leaving the essential cost figure missi |
| g023 | multi_hop | partial | answered (answered) | ok | The answer omits the specific steps for transferring ownership and the requirement that the new owner be an existing verified member, which are essential facts  |
| g028 | comparison | partial | abstained (answered) | ok | The answer correctly identifies Business as the plan with SSO and audit log and provides the Plus price, but it fails to give the Business price needed to compu |
| g041 | ambiguous | partial | clarified (clarified) | ok | The answer omits the essential fact that monthly plans after 1 March 2026 are non‑refundable, though it provides other correct details. |
| g042 | ambiguous | partial | abstained (clarified) | off_topic | The answer does not provide the specific per‑plan size limits required to answer the question, only stating that the information is unavailable, though it corre |
| g039 | ambiguous | correct | answered (clarified) | ok | The chatbot provides the same pricing details and currency/tax information as the reference answer, with no contradictions. |

## Cost

| Metric | Value |
|---|---|
| judge_errors | 0 |
| usage.generation.cache_hits | 105 |
| usage.generation.calls | 0 |
| usage.generation.completion_tokens | 0 |
| usage.generation.prompt_tokens | 0 |
| usage.judge.cache_hits | 319 |
| usage.judge.calls | 90 |
| usage.judge.completion_tokens | 56086 |
| usage.judge.failures | 0 |
| usage.judge.judgments | 90 |
| usage.judge.prompt_tokens | 73212 |
| usage.judge.retries | 0 |
