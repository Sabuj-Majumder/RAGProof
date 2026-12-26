"""Two runs side by side: metric deltas, which items started or stopped passing, and
config differences.

    python scripts/compare_runs.py artifacts/eval_runs/<A> artifacts/eval_runs/<B>
"""
import argparse

import _bootstrap  # noqa: F401  (puts src/ on the import path, quiets model loading)
from rag_app.console import clean_errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("a")
    parser.add_argument("b")
    args = parser.parse_args()
    from rag_eval import commands

    commands.compare_runs(args)


if __name__ == "__main__":
    with clean_errors():
        main()
