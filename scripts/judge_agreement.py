"""Judge validation, step 2: your labels vs the judge's verdicts. Agreement, Cohen's kappa,
confusion matrix and every disagreement with the judge's reason.

    python scripts/judge_agreement.py artifacts/eval_runs/<dir>
"""
import argparse

import _bootstrap  # noqa: F401  (puts src/ on the import path, quiets model loading)
from rag_app.console import clean_errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    args = parser.parse_args()
    from rag_eval import commands

    commands.judge_agreement(args)


if __name__ == "__main__":
    with clean_errors():
        main()
