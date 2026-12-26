"""The offline eval on the golden set: retriever, generator with golden context,
RAG triad and application level (LLM judge where meaning matters). Writes
artifacts/eval_runs/<time>_<label>/ with report.md. About an hour on the Groq free tier.

    python scripts/eval_run.py --limit 5 --label smoke       # try it on 5 items first
    python scripts/eval_run.py --label baseline
    python scripts/eval_run.py --levels closed_book --label closed-book
    python scripts/eval_run.py --resume artifacts/eval_runs/<dir>

Levels: retriever generator triad application closed_book, or the groups
component (retriever + generator), pipeline (triad), all (the first four).
"""
import argparse

import _bootstrap  # noqa: F401  (puts src/ on the import path, quiets model loading)
from rag_app.console import clean_errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--levels", nargs="+", default=["all"], help="which levels to run (default: all)")
    parser.add_argument("--label", default="run", help="name for the run directory")
    parser.add_argument("--limit", type=int, default=None, help="first N items only")
    parser.add_argument("--ids", nargs="+", default=None, help="specific item IDs")
    parser.add_argument("--resume", default=None, help="continue a run stopped by the quota (everything is cached)")
    args = parser.parse_args()
    from rag_eval import commands

    commands.eval_run(args)


if __name__ == "__main__":
    with clean_errors():
        main()
