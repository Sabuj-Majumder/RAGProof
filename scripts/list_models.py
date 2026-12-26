"""List the models your Groq API key can use (check before setting GENERATOR_MODEL or EVAL_JUDGE_MODEL).

    python scripts/list_models.py
"""
import argparse

import _bootstrap  # noqa: F401  (puts src/ on the import path, quiets model loading)
from rag_app.console import clean_errors


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    from rag_app.config import get_settings
    from rag_app.pipeline import build_llm

    for model in build_llm(get_settings()).list_models():
        print(model)


if __name__ == "__main__":
    with clean_errors():
        main()
