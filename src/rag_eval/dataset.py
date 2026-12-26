"""Golden-set loading, evidence -> chunk relevance labels, and golden contexts.

Evidence is stored as quotes, so relevance is computed against whatever
chunking the index uses: a chunk is relevant to a quote if it holds at least
half of the quote, or at least half of the chunk is quote text.
"""
import hashlib
import json
import re
from pathlib import Path

from rag_app.ingestion.chunking import chunk_meta, slugify, split_sections
from rag_app.ingestion.loader import load_documents
from rag_app.schemas import Chunk, Document

_STRIP = re.compile(r"[*`|#>]")
_SPACE = re.compile(r"\s+")
MIN_FRACTION = 0.5


def load_golden(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def file_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def load_docs(kb_dir: Path) -> dict[str, Document]:
    """All docs, including internal ones: evidence lookup only, not indexing."""
    return {d.doc_id: d for d in load_documents(kb_dir, include_internal=True)}


def normalize(text: str) -> str:
    return _SPACE.sub(" ", _STRIP.sub(" ", text)).strip()


def quote_in_chunk(quote: str, chunk_text: str, doc_body: str) -> bool:
    q, c = normalize(quote), normalize(chunk_text)
    if not q or not c:
        return False
    if q in c:
        return True
    d = normalize(doc_body)
    qs, cs = d.find(q), d.find(c)
    if qs < 0 or cs < 0:
        return False
    shared = max(0, min(qs + len(q), cs + len(c)) - max(qs, cs))
    return shared >= MIN_FRACTION * len(q) or shared >= MIN_FRACTION * len(c)


def evidence_chunk_sets(item: dict, chunks: list[Chunk], docs: dict[str, Document]) -> list[set[str]]:
    """For each evidence quote, the IDs of chunks that hold it. An empty set means
    the chunking lost that quote, which counts as a retrieval miss."""
    by_doc: dict[str, list[Chunk]] = {}
    for c in chunks:
        by_doc.setdefault(c.doc_id, []).append(c)
    out = []
    for e in item["evidence"]:
        body = docs[e["doc_id"]].body
        out.append({c.chunk_id for c in by_doc.get(e["doc_id"], []) if quote_in_chunk(e["quote"], c.text, body)})
    return out


def golden_contexts(item: dict, docs: dict[str, Document]) -> list[Chunk]:
    """The full sections that contain the evidence: perfect context for testing
    the generator in isolation."""
    out, seen = [], set()
    for e in item["evidence"]:
        key = (e["doc_id"], e["section"])
        if key in seen:
            continue
        seen.add(key)
        doc = docs[e["doc_id"]]
        text = dict(split_sections(doc.body, doc.title)).get(e["section"])
        if text is None:
            raise KeyError(f"{item['id']}: section {e['section']!r} not found in {e['doc_id']}")
        out.append(Chunk(chunk_id=f"golden:{doc.doc_id}#{slugify(e['section'])}", doc_id=doc.doc_id,
                         title=doc.title, section=e["section"], text=text,
                         metadata=chunk_meta(doc)))
    return out


def fallback_query(item: dict) -> str:
    """Without an LLM rewriter: the user's earlier turns plus the question."""
    users = [m["content"] for m in item["conversation_history"] if m["role"] == "user"]
    return " ".join(users + [item["question"]])
