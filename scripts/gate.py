"""Release gate: absolute thresholds and no-regression checks from data/eval/gates.json.
Exits with 1 on failure, so CI can block a merge.

    python scripts/gate.py artifacts/eval_runs/<run>
    python scripts/gate.py artifacts/eval_runs/<run> --baseline artifacts/eval_runs/<baseline>
"""
import argparse

import _bootstrap  # noqa: F401  (puts src/ on the import path, quiets model loading)
from rag_app.console import clean_errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--baseline", default=None, help="a run to compare against (no-regression rules)")
    parser.add_argument("--gates", default=None, help="rules file (default data/eval/gates.json)")
    args = parser.parse_args()
    from rag_eval import commands

    commands.gate(args)


if __name__ == "__main__":
    with clean_errors():
        main()
