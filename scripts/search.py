"""Retrieval only: the top chunks for a query, with scores and timings. No LLM, no API key.

    python scripts/search.py "can I pay with paypal" -k 5
"""
import argparse

import _bootstrap  # noqa: F401  (puts src/ on the import path, quiets model loading)
from rag_app.console import clean_errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("query")
    parser.add_argument("-k", type=int, default=None, help="number of chunks (default TOP_K)")
    args = parser.parse_args()
    from rag_app.config import get_settings
    from rag_app.pipeline import build_retriever

    results, timings = build_retriever(get_settings()).retrieve_timed(args.query, args.k)
    for rank, sc in enumerate(results, 1):
        print(f"{rank}. [{sc.score:.4f}] {sc.chunk.chunk_id}")
        print(f"   {sc.chunk.text[:160].replace(chr(10), ' ')}...")
    print(f"\ntimings (ms): {timings}")


if __name__ == "__main__":
    with clean_errors():
        main()
