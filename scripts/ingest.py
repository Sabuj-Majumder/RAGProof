"""Build the vector index from the knowledge base (KB_DIR, default data/knowledge_base).

Run it again after editing the docs or any chunking setting; the app refuses to
load an index built from different docs or settings.

    python scripts/ingest.py
"""
import argparse

import _bootstrap  # noqa: F401  (puts src/ on the import path, quiets model loading)
from rag_app.console import clean_errors


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    from rag_app.config import get_settings
    from rag_app.ingestion.indexer import build_index
    from rag_app.retrieval.embeddings import SentenceTransformerEmbedder

    s = get_settings()
    print(f"Loading {s.embedding_model} ...")
    stats = build_index(s, SentenceTransformerEmbedder(s.embedding_model, s.embedding_query_prefix))
    print(f"Indexed {stats.documents} documents into {stats.chunks} chunks "
          f"({s.chunk_strategy}, max {s.chunk_max_chars} chars) in {stats.seconds:.1f}s -> {stats.index_dir}")


if __name__ == "__main__":
    with clean_errors():
        main()
