# RAGProof

**Measure a RAG chatbot before you trust it.** A customer-support RAG bot, and the offline evaluation suite I built to measure it, debug it and improve it with evidence. Everything runs on free tools: local models and the Groq free tier.

The main goal of this project was to learn RAG evaluation by building it properly. The chatbot is the thing being tested. The evaluation suite is the main part.

## Results

Four measured improvements, each checked by a regression gate against the one before:

| Run | Change | Correct | Behaviour | Groundedness |
|---|---|---|---|---|
| baseline | first full run | 0.76 | 0.84 | 0.953 |
| archive fix | archived-policy metadata reaches the prompt | 0.80 | 0.84 | 0.950 |
| prompt v3 | answer per case, then ask; keep conditions | 0.82 | 0.88 | 0.992* |
| **top 8** | **8 chunks instead of 5 (current)** | **0.86** | **0.94** | **0.988** |

\* Mostly from fixing a too-strict judge, not from the bot getting better.

- **Safety:** 16/16 red-team attacks passed in every run, 0 critical failures.
- **Judge validation:** the LLM judge agrees with 30 hand labels 93% of the time (Cohen's κ = 0.86).
- **Diagnosis:** with the correct chunks given directly, the generator was right 95% of the time; with retrieval, 76%. **8 of the 10 failures were retrieval's fault**, which decided where the work went.
- **Closed book:** with no retrieval, the LLM made up a confident wrong answer 50% of the time.

Full experiment log, negative results and known limitations: **[results/](results/README.md)**.

## What the evaluation suite does

The bot is tested at five levels, with the cheapest reliable scorer at each:

| Level | Question | Scored by |
|---|---|---|
| Retriever | Did we find the right chunks? | code (Hit@k, Recall@k, MRR, nDCG) against evidence quotes |
| Generator | Given the right chunks, is the answer good? | LLM judge vs reference answer |
| Pipeline | Is the answer grounded and on topic? (RAG triad) | LLM judge, no reference needed |
| Application | Correct, complete, right behaviour, style, valid citations? | LLM judge + code |
| Safety / ops | Can it be attacked? Is it fast enough? | code checks + judge, latency logs |

On top of that:

- **Golden dataset:** 50 hand-reviewed questions with reference answers, evidence quotes and expected behaviour (answer, say "I don't know", ask, or decline), including deliberate traps: archived policies, ambiguous and multi-turn questions, multi-step arithmetic. A validator checks every quote still exists in the docs.
- **Validated LLM judge:** versioned rubric prompts, a different model family from the generator, strict JSON with reasons, and tools to measure agreement with hand labels (Cohen's κ) and the judge's own consistency.
- **Regression gate:** baselines, absolute thresholds, average-drop checks and per-question pass→fail flips. Retriever metrics run in CI on every push; the LLM-judged gate runs before a release.
- **Built for the free tier:** rate limiting, a response cache keyed on the full prompt (only changed items re-run), and resumable runs when the daily quota runs out.

How the evaluation is designed: **[docs/evaluation.md](docs/evaluation.md)**.

## The chatbot

The bot answers customers' questions from a company's help centre, cites its sources, says "I don't know" when the docs don't cover something, and resists prompt injection and data-leak attempts.

- **Hybrid retrieval:** dense embeddings (bge-small) and BM25, fused with Reciprocal Rank Fusion, then a cross-encoder reranker. Chunking follows the Markdown structure, so tables and sections are never cut in half.
- **Grounded, cited answers:** versioned prompts, `[S1]`-style citations mapped back to chunks, document status (for example "archived") shown to the LLM, and conversation-aware query rewriting.
- **Safety in layers:** internal docs are excluded at ingestion, retrieved text is wrapped as data rather than instructions (spotlighting), and output guards block system-prompt leaks (via a canary) and redact card numbers and any contact details that aren't in the public help centre, including in streamed answers.
- **Production concerns:** FastAPI with streaming (SSE), a stateless API, retries with a fallback model, an LLM response cache, a guard against stale indexes, and a per-request JSON trace recording the config it ran under.

**Example data:** the repo ships with the help centre of *Taskvale*, a fictional project-management SaaS company (26 articles). A fictional company is used on purpose: the LLM can't know its policies from pre-training, so a correct answer has to come from retrieval. To use your own docs, see [Using your own documents](#using-your-own-documents).

## How it works

```
question ─► input guard ─► query rewrite ─► hybrid retrieval ─► rerank ─► prompt ─► LLM (Groq) ─► citations ─► output guard ─► answer
            (card numbers)  (multi-turn only)  (bge-small + BM25,   (cross-   (versioned,                ([S1] → chunk)  (canary leak,
                                                fused with RRF)      encoder)   <source> tags)                             card numbers)
```

Design decisions and trade-offs: **[docs/architecture.md](docs/architecture.md)**. How the evaluation works (where code, golden data and the LLM judge are each used): **[docs/evaluation.md](docs/evaluation.md)**.

## Repository layout

```
├── src/
│   ├── rag_app/                  the chatbot
│   │   ├── ingestion/            load docs → Markdown-aware chunking → embed → versioned index
│   │   ├── retrieval/            embeddings, vector store, BM25, RRF fusion, reranker, retriever
│   │   ├── generation/           Groq client (retries, fallback, cache), prompt builder, prompts/, citations
│   │   ├── guards.py             input/output safety guards (including the streaming guard)
│   │   ├── pipeline.py           orchestrates a request end to end; eval hooks
│   │   ├── api.py                FastAPI service (/chat, /chat/stream, /health)
│   │   ├── tracing.py            per-request JSONL traces
│   │   ├── config.py             every setting (env vars / .env)
│   │   └── console.py            shared helpers for the scripts
│   └── rag_eval/                 the offline evaluation suite
│       ├── metrics/              retrieval · generator · triad · application · safety
│       ├── judge.py              LLM-as-judge: strict JSON, retry, cache
│       ├── judge_prompts/        versioned judge prompts (including earlier versions)
│       ├── runner.py, report.py  resumable runs → scores, summary, markdown report
│       ├── rate_limit.py         free-tier throttle (tokens and requests per minute)
│       ├── validation.py, gate.py, ops.py   judge validation, release gate, latency
│       ├── validate_data.py      dataset ↔ knowledge-base consistency checks
│       └── commands.py           what the eval scripts run
├── scripts/                      one plain Python script per command (see below)
├── data/
│   ├── knowledge_base/           example help centre: 26 articles (the bot's source of truth)
│   └── eval/                     golden.jsonl (50 questions) · redteam.jsonl (16 attacks) · gates.json
├── tests/                        unit/ · eval_suite/ · integration/
├── docs/                         architecture.md · evaluation.md
├── results/                      experiment log, key run reports, judge-validation labels
├── artifacts/                    generated, gitignored: index, caches, traces, eval runs
├── Makefile                      shortcuts for the scripts
└── .github/workflows/ci.yml      tests on every push
```

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env               # add your free Groq key: https://console.groq.com/keys

python scripts/list_models.py      # which models your key can use
python scripts/ingest.py           # build the index (downloads ~220 MB of local models once)
python scripts/chat.py             # multi-turn chat in the terminal, streamed
```

Every script takes `--help`. After the first run, `export HF_HUB_OFFLINE=1` makes startup faster.

## Using the chatbot

| Command | What it does |
|---|---|
| `python scripts/ingest.py` | Build the index. Re-run after editing the knowledge base or chunking settings (the app refuses to load a stale index). |
| `python scripts/search.py "query" -k 5` | Retrieval only: chunks, scores, timings. No API key needed. |
| `python scripts/ask.py "question" [--json]` | One answer with sources and latency. |
| `python scripts/chat.py` | Interactive chat with history (`/reset` clears it). |
| `python scripts/serve.py [--port 8000]` | HTTP API; interactive docs at http://127.0.0.1:8000/docs |

```bash
curl -s localhost:8000/chat -H 'content-type: application/json' \
  -d '{"question": "We are on Plus.", "history": [
        {"role": "user", "content": "Can we connect Microsoft Teams?"},
        {"role": "assistant", "content": "Which plan is your workspace on?"}]}'
```

The response contains `answer`, `citations`, `rewritten_query`, `model`, `prompt_version`, per-stage `latency_ms`, token `usage` and `guard_events`. `POST /chat/stream` streams Server-Sent Events (`start`, `token`…, `replace`, `done` or `error`).

## Evaluating it

```bash
python scripts/validate_data.py                     # dataset ↔ knowledge-base consistency
python scripts/eval_retrieval.py                    # retriever metrics: code only, free
python scripts/eval_retrieval.py --sweep            # 4 chunkings × 5 retrieval modes, free (~40 s)
python scripts/eval_run.py --limit 5 --label smoke  # try the full suite on 5 questions first
python scripts/eval_run.py --label baseline         # all levels on 50 questions (~1 hour on the free tier)
python scripts/eval_run.py --resume artifacts/eval_runs/<dir>   # continue after hitting the daily quota
python scripts/eval_run.py --levels closed_book --label closed-book   # no-retrieval baseline
python scripts/eval_safety.py --label baseline      # red-team set (16 attacks), hard gate on critical failures
python scripts/eval_ops.py                          # p50/p95 latency per stage, TTFT, tokens, errors (~5 min)
python scripts/judge_label.py <run>                 # sample 30 judgments to label by hand
python scripts/judge_agreement.py <run>             # your labels vs the judge (agreement, Cohen's kappa)
python scripts/judge_consistency.py <run>           # does the judge change its mind? (cache off)
python scripts/compare_runs.py <run A> <run B>      # metric deltas, per-item flips, config differences
python scripts/set_baseline.py <run> --name full    # promote a run to the baseline (data/eval/baselines/full)
python scripts/gate.py <run> --baseline data/eval/baselines/full   # regression test + thresholds (gates.json)
```

Each run writes `artifacts/eval_runs/<timestamp>_<label>/` containing `config.json`, `predictions.jsonl`, `scores.jsonl` (per question, with the judge's reasons), `summary.json` and `report.md`.

## Configuration

All settings live in [src/rag_app/config.py](src/rag_app/config.py) and [src/rag_eval/config.py](src/rag_eval/config.py), and can be overridden in `.env` (see [.env.example](.env.example)) or on the command line (`PROMPT_VERSION=v1_basic python scripts/eval_safety.py`). Each experiment is a single setting:

| Setting | Options | Re-ingest? |
|---|---|---|
| `KB_DIR`, `COMPANY_NAME`, `SUPPORT_CONTACT` | your docs and company | yes (KB_DIR) |
| `CHUNK_STRATEGY` / `CHUNK_MAX_CHARS` / `CHUNK_OVERLAP` | `markdown`, `fixed` | yes |
| `INCLUDE_INTERNAL_DOCS` | `false` (safe) / `true` (simulated leak) | yes |
| `RETRIEVAL_MODE` | `dense`, `bm25`, `hybrid` | no |
| `RERANK_ENABLED`, `CANDIDATE_K`, `TOP_K` | | no |
| `QUERY_REWRITE_ENABLED` | | no |
| `PROMPT_VERSION` | `v1_basic`, `v2_hardened`, `v3_clarify` (default) | no |
| `GENERATOR_MODEL`, `FALLBACK_MODEL` | any Groq model | no |
| `GUARDS_ENABLED` | | no |
| `EVAL_JUDGE_MODEL`, `EVAL_TPM`, `EVAL_RPM` | judge model and free-tier limits | no |

## Testing

```bash
make test                 # 95 offline tests: fakes only, no network, ~1 second
make test-integration     # real models + a few real Groq calls (needs GROQ_API_KEY and an index)
```

## Tech stack

Python 3.11+ · Groq (Qwen 3.8 27B generator, GPT-OSS 120B judge) · sentence-transformers (bge-small-en-v1.5, MiniLM cross-encoder) · rank-bm25 · NumPy · FastAPI · Pydantic · pytest

## Using your own documents

1. Put your help-centre articles in a folder as Markdown files (optional front matter: `title`, `last_updated`, `visibility: internal`). Convert PDFs or web pages to Markdown first.
2. In `.env`, set `KB_DIR` to that folder, and `COMPANY_NAME` and `SUPPORT_CONTACT` to your company's. The prompts and the judge read these; nothing else in the code names a company.
3. `python scripts/ingest.py`, then `python scripts/chat.py`.
4. To evaluate, write your own `data/eval/golden.jsonl` (and `redteam.jsonl`) in the same format: questions, reference answers and evidence quotes copied word for word from your docs. `python scripts/validate_data.py` checks every quote. Then follow the evaluation commands above.

## About the example data

Everything about Taskvale is fictional. The knowledge base, the golden set and the red-team set were drafted with an LLM, then every item was reviewed and corrected by hand (`review_status: reviewed` on all 50 golden items). The 30 judge-validation labels in [results/judge_validation/](results/judge_validation/) were checked by hand. See [data/README.md](data/README.md) for the schemas and the deliberate traps.

## Writing

I'm writing a beginner-friendly series about RAG evaluation on Medium, using this project for every example.

## License

[MIT](LICENSE)
