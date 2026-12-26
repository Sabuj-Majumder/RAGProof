"""Check the eval datasets against the knowledge base: every evidence quote must appear,
word for word, in the section it names. Also counts how many items you've reviewed.

    python scripts/validate_data.py
"""
import argparse

import _bootstrap  # noqa: F401  (puts src/ on the import path, quiets model loading)
from rag_app.console import clean_errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args = parser.parse_args()
    from rag_eval import commands

    commands.validate_data(args)


if __name__ == "__main__":
    with clean_errors():
        main()
