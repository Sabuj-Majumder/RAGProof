"""Interactive multi-turn chat in the terminal, streamed. /reset clears the history, /exit quits.

    python scripts/chat.py
"""
import argparse

import _bootstrap  # noqa: F401  (puts src/ on the import path, quiets model loading)
from rag_app.console import clean_errors


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    from rag_app.guards import InputRejected
    from rag_app.pipeline import RAGPipeline

    pipeline = RAGPipeline.from_settings()
    history: list[dict] = []
    print(f"{pipeline.settings.company_name} support. Type /reset to start over, /exit to quit.\n")
    while True:
        try:
            question = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if question in ("/exit", "/quit"):
            return
        if question == "/reset":
            history.clear()
            print("(conversation cleared)\n")
            continue
        if not question:
            continue
        try:
            print("bot> ", end="", flush=True)
            result = None
            for event in pipeline.stream(question, history):
                if event["type"] == "token":
                    print(event["text"], end="", flush=True)
                elif event["type"] == "replace":
                    print(f"\n[answer replaced by guard] {event['text']}", end="")
                elif event["type"] == "done":
                    result = event["result"]
            print()
            if result:
                cited = ", ".join(f"[{c['marker']}] {c['title']}" for c in result["citations"])
                if cited:
                    print(f"     sources: {cited}")
                print(f"     ttft {result['latency_ms'].get('ttft')} ms, total {result['latency_ms']['total']} ms\n")
                history += [{"role": "user", "content": question},
                            {"role": "assistant", "content": result["answer"]}]
        except InputRejected as exc:
            print(f"\n(rejected: {exc})\n")


if __name__ == "__main__":
    with clean_errors():
        main()
