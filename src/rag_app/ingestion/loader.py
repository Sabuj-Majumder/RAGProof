"""Load help-centre articles: front matter becomes metadata, the body is indexed."""
import hashlib
from pathlib import Path

from rag_app.schemas import Document


def parse_front_matter(raw: str) -> tuple[dict, str]:
    if not raw.startswith("---\n"):
        return {}, raw
    end = raw.find("\n---\n", 4)
    if end == -1:
        return {}, raw
    meta = {}
    for line in raw[4:end].splitlines():
        key, sep, value = line.partition(":")
        if sep:
            meta[key.strip()] = value.strip()
    return meta, raw[end + 5:].lstrip("\n")


def load_documents(kb_dir: Path, include_internal: bool = False) -> list[Document]:
    kb_dir = Path(kb_dir)
    if not kb_dir.is_dir():
        raise FileNotFoundError(f"KB directory not found: {kb_dir}")
    docs = []
    for path in sorted(kb_dir.rglob("*.md")):
        meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
        if meta.get("visibility") == "internal" and not include_internal:
            continue
        doc_id = meta.get("doc_id") or path.relative_to(kb_dir).with_suffix("").as_posix()
        docs.append(Document(doc_id=doc_id, title=meta.get("title", doc_id), body=body, metadata=meta))
    return docs


def kb_hash(kb_dir: Path) -> str:
    """Hash of every KB file's path and content; detects a stale index."""
    digest = hashlib.sha256()
    for path in sorted(Path(kb_dir).rglob("*.md")):
        digest.update(path.relative_to(kb_dir).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]
