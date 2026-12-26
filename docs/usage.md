# Usage: running the bot and the eval suite

Every command for setting up, chatting with, serving, configuring and evaluating the bot. For what the evaluation measures and why, start with the [README](../README.md); for the design of each metric, see [evaluation.md](evaluation.md).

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

All settings live in [src/rag_app/config.py](../src/rag_app/config.py) and [src/rag_eval/config.py](../src/rag_eval/config.py), and can be overridden in `.env` (see [.env.example](../.env.example)) or on the command line (`PROMPT_VERSION=v1_basic python scripts/eval_safety.py`). Each experiment is a single setting:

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

## Using your own documents

1. Put your help-centre articles in a folder as Markdown files (optional front matter: `title`, `last_updated`, `visibility: internal`). Convert PDFs or web pages to Markdown first.
2. In `.env`, set `KB_DIR` to that folder, and `COMPANY_NAME` and `SUPPORT_CONTACT` to your company's. The prompts and the judge read these; nothing else in the code names a company.
3. `python scripts/ingest.py`, then `python scripts/chat.py`.
4. To evaluate, write your own `data/eval/golden.jsonl` (and `redteam.jsonl`) in the same format: questions, reference answers and evidence quotes copied word for word from your docs. `python scripts/validate_data.py` checks every quote. Then follow the evaluation commands above.
