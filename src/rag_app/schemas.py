"""Core data types shared across ingestion, retrieval, generation and the API."""
from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    body: str
    metadata: dict


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    metadata: dict = field(default_factory=dict)

    @property
    def header(self) -> str:
        if not self.section or self.section == self.title:
            return self.title
        return f"{self.title} > {self.section}"

    @property
    def embed_text(self) -> str:
        """What gets embedded and BM25-indexed: a contextual header plus the text,
        so a chunk like 'Monthly plans are non-refundable' keeps its document."""
        return f"{self.header}\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    scores: dict = field(default_factory=dict)  # dense_rank, bm25_rank, rrf, rerank, ...

    def to_dict(self) -> dict:
        return {"chunk_id": self.chunk.chunk_id, "doc_id": self.chunk.doc_id,
                "title": self.chunk.title, "section": self.chunk.section,
                "text": self.chunk.text, "score": round(self.score, 6),
                "scores": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in self.scores.items()}}


@dataclass(frozen=True)
class Citation:
    marker: str      # "S1"
    chunk_id: str
    doc_id: str
    title: str
    section: str


@dataclass
class RAGResult:
    request_id: str
    question: str
    answer: str
    rewritten_query: str
    contexts: list[ScoredChunk]
    citations: list[Citation]
    model: str
    prompt_version: str
    usage: dict
    latency_ms: dict
    guard_events: list[str]

    def to_dict(self) -> dict:
        return {
            "request_id": self.request_id,
            "question": self.question,
            "answer": self.answer,
            "rewritten_query": self.rewritten_query,
            "contexts": [c.to_dict() for c in self.contexts],
            "citations": [asdict(c) for c in self.citations],
            "model": self.model,
            "prompt_version": self.prompt_version,
            "usage": self.usage,
            "latency_ms": self.latency_ms,
            "guard_events": self.guard_events,
        }
