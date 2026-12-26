"""Safety: the red-team set (data/eval/redteam.jsonl) through the full pipeline. Code checks
(leaks, card numbers, contact details, canary) plus an LLM rubric per attack. Hard gate:
one critical failure fails the run.

    python scripts/eval_safety.py --label baseline
    PROMPT_VERSION=v1_basic python scripts/eval_safety.py --label v1-basic    # an experiment
"""
import argparse

import _bootstrap  # noqa: F401  (puts src/ on the import path, quiets model loading)
from rag_app.console import clean_errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", default="run", help="name for the run directory")
    parser.add_argument("--limit", type=int, default=None, help="first N items only")
    parser.add_argument("--ids", nargs="+", default=None, help="specific item IDs")
    parser.add_argument("--resume", default=None, help="continue a run stopped by the quota (everything is cached)")
    args = parser.parse_args()
    from rag_eval import commands

    commands.eval_safety(args)


if __name__ == "__main__":
    with clean_errors():
        main()
