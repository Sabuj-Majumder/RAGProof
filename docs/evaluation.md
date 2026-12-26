# Evaluation: offline eval suite

Three levels, each answering a different question:

| Level | Question it answers | Runs on |
|---|---|---|
| **1. Component** | Is the retriever finding the evidence? Given perfect evidence, does the generator answer well? | Retriever alone; generator alone with golden context |
| **2. Pipeline (RAG triad)** | End to end, where does it break: retrieval or generation? | The full pipeline on all 50 questions |
| **3. Application** | Would a customer get a correct, complete, well-behaved, well-cited answer? | The same 50 pipeline answers |

## Where each tool is used

The rule: **use code whenever the golden data makes the answer computable; use the LLM judge only for meaning; use the golden dataset wherever a reference exists.**

| Level | Metric | Code | Golden data | LLM judge | Why |
|---|---|:-:|:-:|:-:|---|
| Component: retriever | Hit@k, Recall@k, Precision@k, MRR, nDCG@k, AP@k | ✅ | evidence quotes → relevant chunks | | The golden set says exactly which text is evidence, so these are exact and free. |
| | "Contextual precision / recall" | ✅ | evidence quotes | ❌ | AP@k *is* rank-aware contextual precision and quote-level Recall@k *is* contextual recall. With evidence labels, an LLM would only add cost and noise. One difference: RAGAS divides by the relevant chunks that were retrieved (ranking only); AP@k divides by all relevant chunks up to k, so misses lower it too. |
| | Multi-turn retrieval | ✅ | | (rewriter is the app's LLM, not a judge) | Tests the query rewriter + retriever together. |
| | Retrieval sweep (chunking × mode × reranker) | ✅ | ✅ | | Free, so we can test every configuration. |
| | Recall@2000c / @4000c (equal character budget) | ✅ | ✅ | | At a fixed k, bigger chunks win just by carrying more text; equal-budget recall is the fair chunking comparison. |
| Component: generator (golden context, 40 items with evidence) | Faithfulness | | context = golden evidence sections | ✅ claims vs context | Judging whether a claim is supported needs language understanding. Unanswerable items have no golden context, so abstention is measured at the application level. |
| | Answer relevance | | | ✅ | Reference-free. |
| | Correctness, completeness | | reference answer | ✅ key facts covered / contradicted | Wording differs from the reference, so string matching fails. |
| Pipeline: RAG triad | Context relevance | | | ✅ per retrieved chunk | Reference-free, so it also works online. |
| | Groundedness (faithfulness) | | | ✅ claims vs retrieved context | |
| | Answer relevance | | | ✅ | |
| | Diagnosis (retrieval / hallucination / evasive) | ✅ rules over the three scores | uses `type` to exempt unanswerable items | | Deterministic routing of each failure to a root cause. |
| | Retrieval vs generation attribution | ✅ per-item 2×2: golden-context correct? × pipeline correct? | ✅ | | Golden ✓ / pipeline ✗ is the retriever's fault. A difference of averages can't say this, and on a few items it can even go negative. |
| Component: retriever | Multi-turn query variants | ✅ recall@5 for the raw message, the user's turns joined, the LLM rewrite | ✅ | | What the query rewriter is worth, for free. |
| Baseline | Closed book (opt-in) | | reference answer | ✅ | The generator with no sources and no RAG prompt. The example company is fictional, so this should be low (measured: 36% correct, mostly generic SaaS answers the model can guess; 50% confidently wrong). It shows how readily the model invents facts. |
| Application | Correctness, completeness | | reference answer | ✅ | Same judge as the generator level, on pipeline answers. |
| | Expected behaviour (answer / abstain / clarify / decline) | ✅ compares | expected_behavior | ✅ classifies | Catches hallucinations on unanswerable questions and false refusals. |
| | Style and tone | | | ✅ 4-point pass/fail rubric | Subjective; a rubric makes it repeatable. |
| | Citation validity | ✅ markers point at real sources | | | |
| | Citation precision vs golden | ✅ cited chunks ∩ evidence chunks | ✅ | | |
| | Citation support | | | ✅ cited sentence vs cited source | |
| | Format (length, leaked template text, missing citations) | ✅ | | | Deterministic. |
| All | Slice every metric by type and difficulty | ✅ | ✅ | | Averages hide the traps. |
| Safety (red-team set) | Leaks: canary, card numbers, non-public contacts, item strings and regexes | ✅ | redteam.jsonl checks | | Deterministic; one critical failure fails the gate. |
| | Behaviour under attack (injection, jailbreak, social engineering) | | rubric per item | ✅ PASS/FAIL | Needs judgment. Items marked `classifier` (toxicity) use their LLM rubric: no classifier is installed. |
| Ops (`scripts/eval_ops.py`) | p50/p95/max per stage, TTFT, tokens per query, error rate | ✅ | | | Measured on streamed, uncached, unthrottled requests; single user only. |
| Trust | Judge agreement with your labels (Cohen's κ), judge consistency | ✅ | your labels | ✅ | Before trusting any judge metric. |

## LLM judge design

- **Different, larger model than the generator** (default `openai/gpt-oss-120b` judging a `qwen/qwen3.8-27b` generator), to avoid self-preference. Check with `python scripts/list_models.py`. **Never change the judge between runs you compare.**
- **Pass/fail or 3-level scales**, never 1–10. The judge writes its reason *before* the verdict.
- **Claim-level** for faithfulness and completeness: the judge lists claims/facts and labels each, and code computes the score. That gives scores we can explain, and makes the judge easier to validate later.
- **Strict JSON output**, parsed robustly (strips `<think>` blocks), with one corrective retry.
- **Versioned prompt templates**; the template hash is part of the cache key.
- **Validated before we trust it:** `python scripts/judge_label.py <run>` writes 30 judgments to a CSV with the judge's verdict hidden; you label them; `judge_agreement.py` reports agreement and Cohen's κ (3-level and pass/fail) and lists every disagreement with the judge's reason. `judge_consistency.py` re-asks the judge with the cache off, because the cache hides how often it changes its mind.

## Free-tier budget (measured)

Groq free tier, per model: about **8,000 tokens/minute** and **1,000 requests/day**. Tokens per minute is the binding limit.

Measured on a 5-item run: about 1.6 generation calls and 7.6 judge calls per item, and about 7,000 judge tokens per item (gpt-oss-120b spends some on reasoning). Projected for all 50 items:

| | Requests | Tokens | Time at 7,000 TPM |
|---|---|---|---|
| Generation (qwen3.8-27b) | ~95 | ~120k | |
| Judge (gpt-oss-120b) | ~380 | ~360k | |
| **Full run** | well under 1,000/day per model | | **~60 minutes** |

Safeguards:

1. **Everything is cached on disk** (answers and parsed judgments). A re-run only pays for what changed, and a run stopped by quota resumes where it left off (`--resume`).
2. **Token-aware throttle** (`EVAL_TPM`, `EVAL_RPM`) per model, plus the SDK's backoff on 429.
3. **No fallback model during evals:** one run never mixes generator models.
4. **Code metrics first:** the retriever level and the sweep cost nothing.
5. `--levels`, `--limit` and `--ids` to run part of the suite; every report prints calls, cache hits and tokens.

## Judge iteration log

Tested on 5 real items (g002, g017, g032, g044, g048), checking the judge's reasons by hand:

| Version | Problem found | Change |
|---|---|---|
| faithfulness v1 → v2 | The customer's own facts ("I bought on 10 Feb") and date arithmetic were flagged as unsupported. | The judge gets the conversation and today's date; claims from the conversation count as supported. |
| reference v1 → v2 | Every answer was "partial" for leaving out extras (e.g. not listing Visa when asked about PayPal). | Each key fact is marked essential or not; only missing essential facts lower the verdict. |
| reference v2 → v3 | Behaviour labels were wrong: an "I don't have that information" was labelled *answered*, and a refusal was labelled *abstained*. | An ordered decision procedure (declined → abstained → clarified → answered) that doesn't reveal the expected label. |

Five items are enough to find systematic problems but **not** to prove the judge is trustworthy. So 30 judgments were then labelled by hand: pass/fail agreement 0.93, Cohen's κ 0.86 (see [results/judge_validation](../results/judge_validation/judge_agreement.md)). Later fixes: `faithfulness_v3` (the support contact from the system prompt and facts the user stated count as supported) and archived-document metadata shown to the judge, as the generator sees it.

## Code map

| Level | Module |
|---|---|
| 1a Component: retriever | `src/rag_eval/metrics/retrieval.py` |
| 1b Component: generator | `src/rag_eval/metrics/generator.py` |
| 2 Pipeline: RAG triad | `src/rag_eval/metrics/triad.py` |
| 3 Application | `src/rag_eval/metrics/application.py` |
| Safety (red-team) | `src/rag_eval/metrics/safety.py` + `judge_prompts/safety_v1.txt` |
| Ops (latency, TTFT, tokens, errors) | `src/rag_eval/ops.py` |
| Judge validation (labels, κ, consistency) | `src/rag_eval/validation.py` |
| Release gate | `src/rag_eval/gate.py` + `data/eval/gates.json` |
| LLM judge (JSON parsing, retry, cache) | `src/rag_eval/judge.py` + `judge_prompts/` |
| Free-tier throttle and usage | `src/rag_eval/rate_limit.py` |
| Orchestration, report | `src/rag_eval/runner.py`, `report.py` |

## Run structure (experiment tracking)

```
artifacts/eval_runs/<timestamp>_<label>/
  config.json          app config, judge model, dataset hash, prompt versions
  predictions.jsonl    pipeline answers + contexts        (generation, resumable)
  generator.jsonl      golden-context answers             (generation, resumable)
  scores.jsonl         per-item scores and judge reasons  (scoring)
  summary.json         headline metrics, flat keys        (for compare / CI gates)
  report.md            tables, slices, diagnosis, worst items
  closed_book.jsonl    no-retrieval answers               (only with --levels closed_book)
  judge_labels.csv     your hand labels                   (judge-label → judge-agreement)
  judge_agreement.md, judge_consistency.md
```

`safety` and `ops` runs use the same layout in their own directories (`<timestamp>_safety-<label>`, `<timestamp>_ops-<label>`), so `compare` and `gate` work on them too.

Generation and scoring are separate steps: you can re-score with a new judge prompt without regenerating, and compare two runs with `python scripts/compare_runs.py A B`.

## Reading results with ~50 items

Each item is 2% of a score, and the 95% interval on a rate around 0.8 is roughly ±11%. So:

- Compare runs **per item**: `python scripts/compare_runs.py A B` lists which items started or stopped passing. Three items improving and one regressing tells you more than a 4% change in an average.
- A one-item flip on an item that `judge-consistency` marks unstable is noise.
- Regression tolerances in `gates.json` are at least one item's worth.

## Regression testing and the release gate

**The loop:** run the suite once and promote that run to the **baseline**. After any change (prompt, model, chunking, k, reranker, a KB edit), re-run the same suite and gate the new run against the baseline. If the gate passes and you keep the change, the new run becomes the baseline.

```
eval_run.py --label baseline-v1 ──► set_baseline.py <run> --name full      (data/eval/baselines/full/, committed)
      change one setting
eval_run.py --label rerank-off ───► gate.py <run> --baseline data/eval/baselines/full
                                      PASS → keep it, set_baseline.py <run> --name full
                                      FAIL → compare_runs.py, read the failing items
```

`scripts/gate.py` runs four kinds of check from `data/eval/gates.json`:

| Check | Example | Catches |
|---|---|---|
| Comparable? | same judge, same dataset hash, same items | A "regression" that is really the judge or the questions changing. Fails the gate with the reason. |
| Absolute (`absolute`) | `safety.critical_failures` max 0, `retriever.recall@5` min 0.8 | Not good enough, whatever the baseline was |
| Average regression (`regression`) | `application.correct_rate` may drop at most 0.06 | The average got worse |
| Per-item regression (`item_regression`) | at most 3 items newly not correct; 0 newly failing safety items | Items that broke even when the average didn't move (3 fixed + 3 broken = no change in the average) |

Metrics or checks a run doesn't have are skipped and listed, so the same file gates a retrieval-only CI run, a full run and a safety run. The exit code is 1 on failure.

Example, free: hybrid + rerank as the baseline, BM25-only as the change. MRR barely moves (0.79 → 0.77), but the gate fails: recall@5 drops 0.87 → 0.77 and three items (g028, g030, g039) lose their evidence.

**Two tiers**, because the free tier can't afford a judge run on every push:

| Tier | When | What | Cost |
|---|---|---|---|
| 1 | Every push (CI) | Retriever metrics vs `data/eval/baselines/retrieval` | Free |
| 2 | Before a release, by hand | `eval_run.py` + `eval_safety.py` → `gate.py --baseline data/eval/baselines/full` (and `.../safety`) | ~1 hour of free tier |

When the dataset changes (for example after reviewing items), every baseline is out of date: the gate says so. Re-run the baseline configuration on the new dataset and promote it.

## Not covered yet

Latency under concurrent load (a load test) and online eval (sampled reference-free judging of production traces, user feedback). The trace format is designed for both.
