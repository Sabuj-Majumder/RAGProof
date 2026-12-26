"""Build and load the on-disk index: chunks.jsonl + embeddings.npy + manifest.json."""
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from rag_app.config import Settings
from rag_app.ingestion.chunking import chunk_documents
from rag_app.ingestion.loader import kb_hash, load_documents
from rag_app.retrieval.embeddings import Embedder
from rag_app.schemas import Chunk

CHUNKS_FILE, VECTORS_FILE, MANIFEST_FILE = "chunks.jsonl", "embeddings.npy", "manifest.json"


class IndexNotReadyError(RuntimeError):
    """The index is missing or was built with different settings."""


@dataclass
class IndexStats:
    documents: int
    chunks: int
    seconds: float
    index_dir: Path


def build_index(settings: Settings, embedder: Embedder) -> IndexStats:
    started = time.perf_counter()
    docs = load_documents(settings.kb_dir, settings.include_internal_docs)
    chunks = chunk_documents(docs, settings.chunk_strategy, settings.chunk_max_chars, settings.chunk_overlap)
    vectors = embedder.embed_documents([c.embed_text for c in chunks])

    out = Path(settings.index_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / CHUNKS_FILE, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
    np.save(out / VECTORS_FILE, vectors.astype(np.float32))
    manifest = {
        "fingerprint": settings.ingest_fingerprint(),
        "kb_hash": kb_hash(settings.kb_dir),
        "documents": len(docs),
        "chunks": len(chunks),
        "embedding_dim": int(vectors.shape[1]),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return IndexStats(len(docs), len(chunks), time.perf_counter() - started, out)


def load_index(settings: Settings) -> tuple[list[Chunk], np.ndarray, dict]:
    index_dir = Path(settings.index_dir)
    manifest_path = index_dir / MANIFEST_FILE
    if not manifest_path.exists():
        raise IndexNotReadyError(f"No index at {index_dir}. Run: python scripts/ingest.py")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["fingerprint"] != settings.ingest_fingerprint():
        raise IndexNotReadyError(
            "Index was built with different settings "
            f"({manifest['fingerprint']} vs {settings.ingest_fingerprint()}). Run: python scripts/ingest.py")
    if manifest["kb_hash"] != kb_hash(settings.kb_dir):
        raise IndexNotReadyError("The KB changed since the index was built. Run: python scripts/ingest.py")
    with open(index_dir / CHUNKS_FILE, encoding="utf-8") as f:
        chunks = [Chunk(**json.loads(line)) for line in f if line.strip()]
    vectors = np.load(index_dir / VECTORS_FILE)
    if len(chunks) != vectors.shape[0]:
        raise IndexNotReadyError("chunks.jsonl and embeddings.npy are out of sync. Re-run ingest.")
    return chunks, vectors, manifest
