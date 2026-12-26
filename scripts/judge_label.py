"""Judge validation, step 1: sample judgments from a run into judge_labels.csv, with the
judge's verdict hidden. Fill in human_verdict (correct / partial / incorrect) by hand,
then run judge_agreement.py.

    python scripts/judge_label.py artifacts/eval_runs/<dir> --n 30
"""
import argparse

import _bootstrap  # noqa: F401  (puts src/ on the import path, quiets model loading)
from rag_app.console import clean_errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="an eval_run.py run directory")
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    from rag_eval import commands

    commands.judge_label(args)


if __name__ == "__main__":
    with clean_errors():
        main()
