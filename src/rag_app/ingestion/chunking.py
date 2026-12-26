"""Chunking strategies.

`markdown` (default): one or more chunks per heading section. Blocks
(paragraphs, lists, tables) are never split unless a single block is bigger
than the limit; an oversized table is split by rows with its header repeated,
so every chunk with a table row still says what the columns mean.

`fixed`: sliding character window with overlap. Kept as the naive baseline
for the chunking experiment.
"""
import re

from rag_app.schemas import Chunk, Document

HEADING = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "section"


def split_sections(body: str, title: str) -> list[tuple[str, str]]:
    """[(section heading, section text)], splitting on #, ## and ### headings."""
    sections, name, lines = [], title, []
    for line in body.splitlines():
        m = HEADING.match(line)
        if m:
            if "\n".join(lines).strip():
                sections.append((name, "\n".join(lines).strip()))
            name, lines = m.group(2), []
        else:
            lines.append(line)
    if "\n".join(lines).strip():
        sections.append((name, "\n".join(lines).strip()))
    return sections


def split_blocks(text: str) -> list[str]:
    """Blank-line separated blocks. Tables and lists have no blank lines inside,
    so each stays one block."""
    return [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]


def _is_table(block: str) -> bool:
    return all(line.lstrip().startswith("|") for line in block.splitlines())


def _pack(pieces: list[str], max_chars: int, sep: str) -> list[str]:
    out, current = [], ""
    for piece in pieces:
        candidate = f"{current}{sep}{piece}" if current else piece
        if len(candidate) <= max_chars or not current:
            current = candidate
        else:
            out.append(current)
            current = piece
    if current:
        out.append(current)
    return out


def split_oversized(block: str, max_chars: int) -> list[str]:
    lines = block.splitlines()
    if _is_table(block) and len(lines) > 2:
        header = "\n".join(lines[:2])
        budget = max(max_chars - len(header) - 1, 1)
        return [f"{header}\n{rows}" for rows in _pack(lines[2:], budget, "\n")]
    if len(lines) > 1:  # list or multi-line block
        pieces = lines
        sep = "\n"
    else:
        pieces = SENTENCE_END.split(block)
        sep = " "
    out = []
    for piece in _pack(pieces, max_chars, sep):
        # A single sentence/line longer than the limit: hard split as a last resort.
        out.extend(piece[i:i + max_chars] for i in range(0, len(piece), max_chars))
    return out


def chunk_markdown(doc: Document, max_chars: int) -> list[Chunk]:
    chunks = []
    for section, text in split_sections(doc.body, doc.title):
        blocks = []
        for block in split_blocks(text):
            blocks.extend([block] if len(block) <= max_chars else split_oversized(block, max_chars))
        for i, piece in enumerate(_pack(blocks, max_chars, "\n\n")):
            chunks.append(Chunk(
                chunk_id=f"{doc.doc_id}#{slugify(section)}:{i}",
                doc_id=doc.doc_id, title=doc.title, section=section, text=piece,
                metadata=chunk_meta(doc)))
    return chunks


def chunk_fixed(doc: Document, max_chars: int, overlap: int) -> list[Chunk]:
    if overlap >= max_chars:
        raise ValueError("chunk_overlap must be smaller than chunk_max_chars")
    chunks, start, i = [], 0, 0
    body = doc.body
    while start < len(body):
        piece = body[start:start + max_chars].strip()
        if piece:
            chunks.append(Chunk(chunk_id=f"{doc.doc_id}:fixed:{i}", doc_id=doc.doc_id,
                                title=doc.title, section="", text=piece, metadata=chunk_meta(doc)))
            i += 1
        start += max_chars - overlap
    return chunks


# Document-level facts every chunk must carry. "status" and "applies_to" matter most: a section
# split out of an archived article loses the article's "this is archived" sentence, so without
# them the LLM reads an old rule as the current one.
CHUNK_META_KEYS = ("category", "last_updated", "visibility", "status", "applies_to")


def chunk_meta(doc: Document) -> dict:
    return {k: doc.metadata[k] for k in CHUNK_META_KEYS if k in doc.metadata}


def chunk_documents(docs: list[Document], strategy: str, max_chars: int, overlap: int = 0) -> list[Chunk]:
    out = []
    for doc in docs:
        if strategy == "markdown":
            out.extend(chunk_markdown(doc, max_chars))
        elif strategy == "fixed":
            out.extend(chunk_fixed(doc, max_chars, overlap))
        else:
            raise ValueError(f"unknown chunk strategy: {strategy}")
    ids = [c.chunk_id for c in out]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate chunk IDs; check for repeated headings within a document")
    return out
