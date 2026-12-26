"""Promote a run to a baseline: copies its config, summary and per-item scores to
data/eval/baselines/<name>/ (commit that folder). Later runs are regression-tested
against it with gate.py --baseline.

    python scripts/set_baseline.py artifacts/eval_runs/<dir> --name full --note "v2 prompt, hybrid+rerank"
    python scripts/set_baseline.py artifacts/eval_runs/<safety dir> --name safety
"""
import argparse

import _bootstrap  # noqa: F401  (puts src/ on the import path, quiets model loading)
from rag_app.console import clean_errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="the run directory to promote")
    parser.add_argument("--name", default="full", help="baseline name: full, safety, retrieval, ...")
    parser.add_argument("--note", default=None, help="why this run is the new baseline")
    parser.add_argument("--force", action="store_true", help="allow an incomplete run")
    args = parser.parse_args()
    from rag_eval import commands

    commands.set_baseline(args)


if __name__ == "__main__":
    with clean_errors():
        main()
