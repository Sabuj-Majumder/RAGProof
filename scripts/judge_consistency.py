"""Judge consistency: re-judge answers with the cache off. Does the judge change its mind?

    python scripts/judge_consistency.py artifacts/eval_runs/<dir> --n 10 --repeats 3
"""
import argparse

import _bootstrap  # noqa: F401  (puts src/ on the import path, quiets model loading)
from rag_app.console import clean_errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    from rag_eval import commands

    commands.judge_consistency(args)


if __name__ == "__main__":
    with clean_errors():
        main()
