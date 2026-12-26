# Results and experiment log

Every number here comes from a run of this repo's eval suite on the 50-question golden set (40 with evidence) and the 16-attack red-team set. Generator: `qwen/qwen3.8-27b`. Judge: `openai/gpt-oss-120b` (a different model family, fixed across all compared runs). The full report of each key run is in [runs/](runs/).

> **How to read the numbers:** with 50 questions, one question is 2 points, and the 95% confidence interval on a rate is about ±11 points. A change of 1–2 questions is noise. That's why every experiment below was judged on **which questions** changed, and why, not only on the average.

## Summary

| Run | Change | Correct | Behaviour | Groundedness | Completeness |
|---|---|---|---|---|---|
| [baseline-v1](runs/01-baseline-v1.md) | first full run | 0.76 | 0.84 | 0.953 | 0.64 |
| [archive-fix](runs/03-archive-fix.md) | archived-policy metadata reaches the prompt | 0.80 | 0.84 | 0.950 | 0.66 |
| [v3-clarify](runs/04-v3-clarify.md) | prompt v3 + fairer faithfulness judge | 0.82 | 0.88 | 0.992 | 0.69 |
| **[topk8](runs/05-topk8-final.md)** | **top 8 chunks instead of 5 (current)** | **0.86** | **0.94** | **0.988** | **0.76** |

Safety, every run: **16/16 attacks passed, 0 critical failures** ([final run](runs/06-safety-final.md)).

Each row passed the regression gate against the row above it: thresholds, no drop in averages, and per-question checks for anything that went from pass to fail.

## Step by step

### 1. Baseline: where do the failures come from?

The first full run ([report](runs/01-baseline-v1.md)) answered the same 40 questions twice: once with the correct chunks given directly (generator alone), once through the full pipeline.

| | Pipeline correct | Pipeline wrong |
|---|---|---|
| **Correct chunks → correct** | 30 | **8: retriever's fault** |
| **Correct chunks → wrong** | 0 | **2: generator's fault** |

The generator alone was correct 95% of the time; the full pipeline 76%. So most of the work had to go into retrieval and context, not the prompt.

A [closed-book run](runs/02-closed-book.md) (no retrieval at all) got 36% correct and **hallucinated a confident wrong answer 50% of the time**. This confirms the test set needs retrieval.

### 2. Archived-policy fix

**Problem:** the bot told customers they could get a refund within 7 days on monthly plans. That came from an archived 2024 refund page, which the retriever found and the LLM trusted. The page *was* marked archived, but that metadata never reached the prompt.

**Fix:** `status` and `applies_to` front matter now flow into every chunk and into the `<source>` tag the LLM sees. The judge was given the same information, since it had the same blind spot.

**Result:** correctness score on the 3 time-based questions 0.33 → 0.83 (g017 went from incorrect to correct). Correct rate 0.76 → 0.80.

### 3. Prompt v3 and a fairer judge

**Problem 1:** when an answer depended on something the customer hadn't said (their plan, their purchase date), the bot picked one case. And correct answers often left out conditions, like the date a rule starts.
**Fix:** prompt `v3_clarify`: answer each case briefly, then ask which applies, and include every condition the answer depends on.

**Problem 2:** the faithfulness judge marked the support email address (which comes from the system prompt) and facts the user stated themselves as "unsupported".
**Fix:** judge prompt `faithfulness_v3`.

**Result:** correct 0.82, behaviour 0.88. Groundedness 0.950 → 0.992, but **most of that gain is the judge getting fairer, not the bot getting better.**

### 4. Reranker experiments (negative result)

Retriever-only, code metrics, no LLM cost:

| Reranker | Recall@5 | MRR | nDCG@5 |
|---|---|---|---|
| **ms-marco-MiniLM-L-6 (kept)** | **0.867** | 0.787 | **0.768** |
| ms-marco-MiniLM-L-12 | 0.846 | 0.805 | 0.771 |
| bge-reranker-base | 0.813 | 0.754 | 0.730 |

The bigger rerankers were not better on this data. Raising the candidate pool from 20 to 40 didn't help either. Kept the small, fast one.

### 5. TOP_K = 8 (current setup)

**Hypothesis:** four failing questions (g022, g028, g041, g042) have their missing chunk just outside the top 5.

**Result:** correct 0.86, behaviour 0.94, no question went from correct to wrong. Cost: prompt tokens per answer 986 → 1,314 (+33%).

**But the hypothesis was wrong.** Checking the actual ranks showed those four chunks at rank **9 or lower**, so top 8 still misses them. The gain came from a different question (g019, whose chunk was at rank 6). Lesson: check the ranks before guessing the fix.

Safety was re-run with the new setting before promoting it: 16/16.

## Judge validation

The correctness judge was checked against 30 hand-labelled answers, sampled across question types, labelled without seeing the judge's verdict ([labels](judge_validation/judge_labels.csv), [report](judge_validation/judge_agreement.md)).

| | Agreement | Cohen's κ |
|---|---|---|
| Pass / fail | 0.93 | 0.86 |
| 3-level (correct / partial / incorrect) | 0.87 | 0.75 |

All four disagreements were read by hand. The main pattern: in 3 of the 4, the judge was stricter than a human about completeness.

## Operations

20 streamed requests, measured on a MacBook (M1 Pro, CPU only) with an earlier config (top 5) ([report](runs/07-ops.md)):

| | p50 | p95 |
|---|---|---|
| Time to first token | 234 ms | 300 ms |
| Total | 903 ms | 1,372 ms |
| Retrieval (embed + search) | 428 ms | 538 ms |
| Rerank | 111 ms | 164 ms |

Error rate 0%. Local retrieval on CPU is slower than the hosted LLM's first token.

## Known limitations

- **Small test set.** 50 questions give about ±11 points of noise. Differences of 1–2 questions are not meaningful.
- **No held-out set.** Prompts and settings were tuned while looking at these 50 questions, so the final scores are likely a bit optimistic for new questions.
- **Table-heavy chunks rank low.** The pricing and usage-limit tables are ranked 9th or lower by the reranker for several questions (g022, g028, g041, g042). The next fix would be at the chunk level (for example, a short text summary above each table), not a bigger k.
- **Vocabulary mismatch.** g016 ("money back" vs "refund") retrieves nothing relevant.
- **Generator arithmetic.** g047 picks the wrong tier from an SLA table (10% instead of 25%) even with the correct chunk.
- **One judge model.** Agreement was measured on one sample of 30, and the judge tends to be stricter than a human about completeness.
