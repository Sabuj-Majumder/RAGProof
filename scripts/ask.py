"""One question, one answer, with sources and latency.

    python scripts/ask.py "do you take paypal?"
    python scripts/ask.py "do you take paypal?" --json     # the full result
"""
import json

import argparse

import _bootstrap  # noqa: F401  (puts src/ on the import path, quiets model loading)
from rag_app.console import clean_errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = parser.parse_args()
    from rag_app.pipeline import RAGPipeline

    result = RAGPipeline.from_settings().answer(args.question)
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
        return
    print(f"\n{result.answer}\n")
    if result.citations:
        print("Sources:")
        for c in result.citations:
            print(f"  [{c.marker}] {c.title} > {c.section}  ({c.chunk_id})")
    if result.guard_events:
        print(f"Guard events: {result.guard_events}")
    print(f"Latency (ms): {result.latency_ms}   model: {result.model}   prompt: {result.prompt_version}")


if __name__ == "__main__":
    with clean_errors():
        main()
