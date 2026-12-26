"""Ops: p50/p95/max latency per stage, time to first token, tokens per query and error rate,
from streamed, uncached requests sent one at a time (single-user numbers).

    python scripts/eval_ops.py                 # 20 requests, 15 s apart (~5 min)
"""
import argparse

import _bootstrap  # noqa: F401  (puts src/ on the import path, quiets model loading)
from rag_app.console import clean_errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", default="run")
    parser.add_argument("--n", type=int, default=20, help="first N golden items")
    parser.add_argument("--ids", nargs="+", default=None)
    parser.add_argument("--pause", type=float, default=15.0, help="seconds between requests (free-tier limits)")
    args = parser.parse_args()
    from rag_eval import commands

    commands.eval_ops(args)


if __name__ == "__main__":
    with clean_errors():
        main()
