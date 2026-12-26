"""Component level, retriever: Hit@k, Recall@k (contextual recall), Precision@k, MRR,
nDCG, AP@k (contextual precision), equal-budget recall, and multi-turn query variants.
Code only: no LLM judge, free.

    python scripts/eval_retrieval.py
    python scripts/eval_retrieval.py --sweep                    # 4 chunkings x 5 retrieval modes (~40 s)
    python scripts/eval_retrieval.py --no-rewrite --out data/eval/baselines/retrieval   # CI baseline
"""
import argparse

import _bootstrap  # noqa: F401  (puts src/ on the import path, quiets model loading)
from rag_app.console import clean_errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep", action="store_true", help="every chunking x mode x reranker combination")
    parser.add_argument("--no-rewrite", action="store_true", help="don't use the LLM rewriter for multi-turn items")
    parser.add_argument("--out", default=None, help="save summary.json here (for gate.py / compare_runs.py)")
    args = parser.parse_args()
    from rag_eval import commands

    commands.eval_retrieval(args)


if __name__ == "__main__":
    with clean_errors():
        main()
