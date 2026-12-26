"""Turn [S1]-style markers in the answer into chunk citations."""
import re

from rag_app.schemas import Citation, ScoredChunk

GROUP = re.compile(r"\[(S\d+(?:\s*,\s*S\d+)*)\]")


def extract_citations(answer: str, contexts: list[ScoredChunk]) -> tuple[list[Citation], list[str]]:
    """Return (citations in first-mention order, invalid markers).
    An invalid marker points at a source that wasn't in the context, which is
    itself a hallucination signal worth tracking."""
    citations, invalid, seen = [], [], set()
    for group in GROUP.findall(answer):
        for marker in re.split(r"\s*,\s*", group):
            if marker in seen:
                continue
            seen.add(marker)
            index = int(marker[1:]) - 1
            if 0 <= index < len(contexts):
                c = contexts[index].chunk
                citations.append(Citation(marker, c.chunk_id, c.doc_id, c.title, c.section))
            else:
                invalid.append(marker)
    return citations, invalid
