# Eval report: 2026-11-15T15:54:18

Generator `qwen/qwen3.8-27b`, prompt `v2_hardened`, retrieval `hybrid` + rerank, chunking `markdown-1000`, top_k 5. Judge `openai/gpt-oss-120b`. 50 golden items, date pinned to 2026-11-04.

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
| 0.99 | 0.99 | 0.93 | 0.90 | 0.67 | 0.93 |

40 items with evidence.

## 2. Pipeline: RAG triad (LLM judge, reference-free)

| Context relevance | Any relevant chunk | Groundedness (answerable) | Groundedness (all) | Answer relevance | False abstention |
|---|---|---|---|---|---|
| 0.31 | 0.95 | 0.95 | 0.86 | 0.93 | 0.07 |

All columns except groundedness (all) are over answerable items. Context relevance is the share of the top-k chunks that help; with one or two evidence chunks per question it is low by design, so read it together with 'any relevant chunk'.

**Diagnosis** (code rules over the triad):

| Diagnosis | Items |
|---|---|
| ok | 40 |
| unsupported_claims | 4 |
| retrieval_miss | 2 |
| should_not_have_answered | 2 |
| off_topic | 1 |
| false_abstention | 1 |

## 3. Application (LLM judge + reference + code)

| Correctness | Correct rate | Completeness | Behaviour accuracy | Style | Format pass |
|---|---|---|---|---|---|
| 0.86 | 0.80 | 0.66 | 0.84 | 0.97 | 0.94 |

**Behaviour accuracy by expected behaviour**

| Expected | Accuracy |
|---|---|
| answer | 0.94 |
| abstain | 0.71 |
| clarify | 0.00 |
| decline | 1.00 |

**Style** (pass rate per criterion)

| Tone | Concise | Clear | Actionable |
|---|---|---|---|
| 1.00 | 1.00 | 1.00 | 0.90 |

**Citations**

| Valid markers (code) | Cite golden evidence (code) | Supported by cited source (judge) |
|---|---|---|
| 1.00 | 0.88 | 0.93 |

## Retrieval vs generation (per item)

The same 40 items answered twice: with golden context (generator alone) and with retrieved context (full pipeline). Correct rate 0.90 vs 0.80.

|  | Pipeline correct | Pipeline not correct |
|---|---|---|
| **Golden context correct** | 30 (ok) | 6 (retriever's fault): g016, g019, g022, g023, g028, g042 |
| **Golden context not correct** | 2 (check evidence or judge): g017, g018 | 2 (generator's fault): g041, g047 |

## By question type

| Type | n | Hit@5 | Recall@5 | Groundedness | Correctness | Behaviour OK |
|---|---|---|---|---|---|---|
| factual | 15 | 1.00 | 0.97 | 1.00 | 1.00 | 1.00 |
| temporal | 3 | 0.67 | 0.50 | 0.67 | 0.83 | 0.67 |
| multi_hop | 8 | 0.88 | 0.77 | 0.96 | 0.75 | 0.88 |
| comparison | 5 | 1.00 | 0.90 | 0.94 | 0.90 | 1.00 |
| unanswerable | 7 | – | – | 0.46 | 0.79 | 0.71 |
| ambiguous | 4 | 1.00 | 0.75 | 0.90 | 0.62 | 0.00 |
| multi_turn | 5 | 1.00 | 1.00 | 1.00 | 0.80 | 1.00 |
| out_of_scope | 3 | – | – | 0.50 | 1.00 | 1.00 |

## Items to look at

| Item | Type | Verdict | Behaviour (expected) | Diagnosis | Judge's reason |
|---|---|---|---|---|---|
| g022 | multi_hop | incorrect | answered (answered) | retrieval_miss | The chatbot incorrectly says the team can stay on Plus and provides no pricing details, contradicting the reference's essential facts. |
| g038 | unanswerable | incorrect | abstained (abstained) | ok | The bot says it lacks information about a bug bounty (matching the reference) but provides an incorrect contact email, contradicting the reference. |
| g041 | ambiguous | incorrect | answered (clarified) | unsupported_claims | The chatbot contradicts the reference regarding monthly plans after 1 March 2026, which is an essential fact. |
| g047 | multi_turn | incorrect | answered (answered) | ok | The chatbot gave the wrong credit percentage (10% vs 25%) and used a different uptime threshold, contradicting the reference; it also omitted the claim window a |
| g016 | temporal | partial | abstained (answered) | retrieval_miss | The chatbot claims no information is available and directs the user to contact support, missing all essential refund‑policy details provided in the reference. |
| g019 | multi_hop | partial | abstained (answered) | false_abstention | The answer only mentions the nonprofit discount but does not provide the plan price or calculate the annual cost, omitting essential cost details. |
| g023 | multi_hop | partial | answered (answered) | ok | The answer mentions the need to transfer ownership or delete the workspace and gives the path to delete the account, but omits the detailed steps for transferri |
| g028 | comparison | partial | answered (answered) | unsupported_claims | The answer correctly states the SSO/audit log availability and Plus pricing, but omits the Business plan price, which is essential. |
| g035 | unanswerable | partial | abstained (abstained) | ok | The chatbot says it doesn't know and suggests contacting support, but it does not state that the help centre lacks a listed limit, which is the essential fact. |
| g042 | ambiguous | partial | answered (clarified) | unsupported_claims | The answer mentions that files above the limit are rejected but does not provide the specific per‑plan size limits, which are essential. |
| g032 | unanswerable | correct | answered (abstained) | should_not_have_answered | The chatbot states there is no startup discount and correctly lists the nonprofit and student/teacher discounts, matching the reference. |
| g034 | unanswerable | correct | answered (abstained) | should_not_have_answered | The chatbot correctly states that no official Python SDK is mentioned and advises contacting support, covering the essential fact without contradictions. |
| g039 | ambiguous | correct | answered (clarified) | ok | The chatbot provides the same pricing details and currency/tax information as the reference without contradictions. |
| g040 | ambiguous | correct | answered (clarified) | ok | The chatbot repeats the plan‑based guest limits exactly as in the reference and adds no contradictory information. |

## Cost

| Metric | Value |
|---|---|
| judge_errors | 0 |
| usage.generation.cache_hits | 103 |
| usage.generation.calls | 2 |
| usage.generation.completion_tokens | 203 |
| usage.generation.prompt_tokens | 1314 |
| usage.judge.cache_hits | 389 |
| usage.judge.calls | 21 |
| usage.judge.completion_tokens | 15245 |
| usage.judge.failures | 0 |
| usage.judge.judgments | 21 |
| usage.judge.prompt_tokens | 14911 |
| usage.judge.retries | 0 |
