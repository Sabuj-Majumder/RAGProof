.PHONY: install ingest chat serve test test-integration validate-data eval-retrieval eval-sweep eval eval-closed-book eval-safety eval-ops retrieval-baseline baseline gate clean

# Shortcuts for the scripts in scripts/. Each one is a plain `python scripts/<name>.py`;
# run any of them with --help to see its options.

install:            ## install dependencies (and the packages, editable)
	pip install -e ".[dev]"

ingest:             ## build the vector index from the knowledge base
	python scripts/ingest.py

chat:               ## interactive terminal chat
	python scripts/chat.py

serve:              ## HTTP API on :8000
	python scripts/serve.py

test:               ## offline tests (no network)
	pytest

test-integration:   ## real models + Groq (needs GROQ_API_KEY and an index)
	pytest -m integration

validate-data:      ## check eval datasets against the knowledge base
	python scripts/validate_data.py

eval-retrieval:     ## retriever metrics, code only
	python scripts/eval_retrieval.py

eval-sweep:         ## chunking x retrieval-mode sweep, code only
	python scripts/eval_retrieval.py --sweep

eval:               ## full offline eval (all levels, LLM judge)
	python scripts/eval_run.py --label $(or $(LABEL),run)

eval-closed-book:   ## no-retrieval baseline (generator + judge)
	python scripts/eval_run.py --levels closed_book --label closed-book

eval-safety:        ## red-team set through the full pipeline
	python scripts/eval_safety.py --label $(or $(LABEL),run)

eval-ops:           ## latency, TTFT, tokens, errors: 20 streamed requests (~5 min)
	python scripts/eval_ops.py --label $(or $(LABEL),run)

retrieval-baseline: ## save the CI retrieval baseline (commit data/eval/baselines/retrieval)
	python scripts/eval_retrieval.py --no-rewrite --out data/eval/baselines/retrieval

baseline:           ## promote a run: make baseline RUN=artifacts/eval_runs/<dir> NAME=full
	python scripts/set_baseline.py $(RUN) --name $(or $(NAME),full)

gate:               ## regression test: make gate RUN=artifacts/eval_runs/<dir> NAME=full
	python scripts/gate.py $(RUN) --baseline data/eval/baselines/$(or $(NAME),full)

clean:              ## remove caches and build files (keeps artifacts/)
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache
