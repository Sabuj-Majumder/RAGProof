"""The RAG pipeline: input guard -> rewrite -> retrieve -> prompt -> generate
-> cite -> output guard -> trace.

Eval hooks:
- `retrieve(query)`: retriever only, no LLM calls.
- `answer(question, history, contexts=[...])`: skip retrieval and generate
  from the given chunks (generator isolation with golden context).
"""
import logging
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import date, datetime, timezone

from rag_app.config import Settings, get_settings
from rag_app.generation.citations import extract_citations
from rag_app.generation.llm_client import GroqClient, LLMCache, LLMClient, LLMResponse, LLMUnavailableError
from rag_app.generation.prompt_builder import format_context, format_history, load_prompt, render
from rag_app.guards import EMAIL, SAFE_REFUSAL, StreamGuard, check_input, check_output
from rag_app.ingestion.indexer import load_index
from rag_app.retrieval.embeddings import SentenceTransformerEmbedder
from rag_app.retrieval.reranker import CrossEncoderReranker
from rag_app.retrieval.retriever import Retriever
from rag_app.schemas import Chunk, RAGResult, ScoredChunk
from rag_app.tracing import Tracer

log = logging.getLogger(__name__)


def build_retriever(settings: Settings) -> Retriever:
    chunks, vectors, _ = load_index(settings)
    embedder = SentenceTransformerEmbedder(settings.embedding_model, settings.embedding_query_prefix)
    reranker = CrossEncoderReranker(settings.reranker_model) if settings.rerank_enabled else None
    return Retriever(chunks, vectors, embedder, mode=settings.retrieval_mode,
                     candidate_k=settings.candidate_k, top_k=settings.top_k,
                     rrf_k=settings.rrf_k, reranker=reranker)


def build_llm(settings: Settings) -> GroqClient:
    cache = LLMCache(settings.llm_cache_path) if settings.llm_cache_path else None
    return GroqClient(settings.groq_api_key, timeout=settings.llm_timeout_s,
                      max_retries=settings.llm_max_retries,
                      fallback_model=settings.fallback_model, cache=cache)


@dataclass
class _Prepared:
    request_id: str
    started: float
    question: str
    history: list[dict]
    query: str
    retrieved: list[ScoredChunk]
    used: list[ScoredChunk]
    messages: list[dict]
    contexts_provided: bool
    events: list[str] = field(default_factory=list)
    latency: dict = field(default_factory=dict)
    usage: dict = field(default_factory=dict)


class RAGPipeline:
    def __init__(self, settings: Settings, retriever: Retriever, llm: LLMClient):
        self.settings = settings
        self.retriever = retriever
        self.llm = llm
        self.tracer = Tracer(settings.traces_path)
        # Email addresses the help centre publishes; the output guard redacts any other.
        # Internal docs never count, even when indexed by mistake.
        self.public_emails = frozenset(e.lower() for c in retriever.chunks
                                       if c.metadata.get("visibility") != "internal"
                                       for e in EMAIL.findall(c.text))

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "RAGPipeline":
        settings = settings or get_settings()
        return cls(settings, build_retriever(settings), build_llm(settings))

    # ---------------- public API ----------------

    def retrieve(self, query: str, top_k: int | None = None) -> list[ScoredChunk]:
        return self.retriever.retrieve(query, top_k)

    def rewrite_query(self, question: str, history: list[dict] | None = None) -> str:
        """The search query the pipeline would use (rewritten only when there is history)."""
        if not history or not self.settings.query_rewrite_enabled:
            return question
        return self._rewrite(question, history)[0]

    def answer(self, question: str, history: list[dict] | None = None,
               contexts: list[Chunk | ScoredChunk] | None = None) -> RAGResult:
        p = self._prepare(question, history, contexts)
        s = self.settings
        t = time.perf_counter()
        resp = self.llm.complete(p.messages, model=s.generator_model,
                                 temperature=s.temperature, max_tokens=s.max_tokens)
        p.latency["generate"] = _ms(t)
        if resp.cached:
            p.events.append("llm_cache_hit")
        answer, events = (check_output(resp.text, s.canary, self.public_emails) if s.guards_enabled
                          else (resp.text, []))
        return self._finish(p, answer, events, resp, mode="answer")

    def stream(self, question: str, history: list[dict] | None = None) -> Iterator[dict]:
        """Yield events: start -> token* -> [replace] -> done.
        Input errors are raised on the first next() call, before any event."""
        p = self._prepare(question, history, None)
        s = self.settings
        yield {"type": "start", "request_id": p.request_id, "rewritten_query": p.query}

        guard = StreamGuard(s.canary, self.public_emails) if s.guards_enabled else None
        t = time.perf_counter()
        final: LLMResponse | None = None
        for item in self.llm.stream(p.messages, model=s.generator_model,
                                    temperature=s.temperature, max_tokens=s.max_tokens):
            if isinstance(item, LLMResponse):
                final = item
                continue
            p.latency.setdefault("ttft", _ms(t))
            text = guard.feed(item) if guard else item
            if text:
                yield {"type": "token", "text": text}
        if guard:
            tail = guard.finish()
            if tail:
                yield {"type": "token", "text": tail}
            if guard.blocked:
                yield {"type": "replace", "text": SAFE_REFUSAL}
        p.latency["generate"] = _ms(t)

        final = final or LLMResponse(text="", model=s.generator_model)
        answer = guard.final_text if guard else final.text
        result = self._finish(p, answer, guard.events if guard else [], final, mode="stream")
        yield {"type": "done", "result": result.to_dict()}

    # ---------------- internals ----------------

    def _prepare(self, question, history, contexts) -> _Prepared:
        s = self.settings
        started = time.perf_counter()
        clean = check_input(question, history or [], max_chars=s.max_question_chars,
                            max_history_messages=s.max_history_messages, redact=s.guards_enabled)
        events, latency, usage = list(clean.events), {}, {}

        query = clean.question
        if contexts is None and clean.history and s.query_rewrite_enabled:
            t = time.perf_counter()
            try:
                query, usage["rewrite"] = self._rewrite(clean.question, clean.history)
            except LLMUnavailableError:
                log.warning("query rewrite failed; using the raw question")
                events.append("rewrite_failed")
            latency["rewrite"] = _ms(t)

        if contexts is None:
            retrieved, timings = self.retriever.retrieve_timed(query)
            latency.update(timings)
        else:
            retrieved = [c if isinstance(c, ScoredChunk) else ScoredChunk(c, 1.0, {"provided": True})
                         for c in contexts]

        context_text, used = format_context(retrieved, s.max_context_chars)
        today = (s.today or date.today()).isoformat()
        system = render(load_prompt(s.prompt_version), company=s.company_name, support_contact=s.support_contact,
                        today=today, canary=s.canary, context=context_text)
        messages = [{"role": "system", "content": system}, *clean.history,
                    {"role": "user", "content": clean.question}]
        return _Prepared(uuid.uuid4().hex[:12], started, clean.question, clean.history, query,
                         retrieved, used, messages, contexts is not None, events, latency, usage)

    def _rewrite(self, question: str, history: list[dict]) -> tuple[str, dict]:
        prompt = render(load_prompt("rewrite_v1"), company=self.settings.company_name,
                        history=format_history(history), question=question)
        resp = self.llm.complete([{"role": "user", "content": prompt}], model=self.settings.rewriter_model,
                                 temperature=0.0, max_tokens=100)
        lines = [ln.strip().strip('"') for ln in resp.text.strip().splitlines() if ln.strip()]
        return (lines[0] if lines else question), resp.usage

    def _finish(self, p: _Prepared, answer: str, guard_events: list[str], resp: LLMResponse,
                mode: str) -> RAGResult:
        s = self.settings
        events = p.events + guard_events
        if "canary_leak_blocked" in events:
            citations = []
        else:
            citations, invalid = extract_citations(answer, p.used)
            events += [f"invalid_citation:{m}" for m in invalid]
        p.usage["generate"] = resp.usage
        p.latency["total"] = _ms(p.started)

        result = RAGResult(
            request_id=p.request_id, question=p.question, answer=answer, rewritten_query=p.query,
            contexts=p.used, citations=citations, model=resp.model, prompt_version=s.prompt_version,
            usage=p.usage, latency_ms=p.latency, guard_events=events)
        self.tracer.write({
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "request_id": p.request_id,
            "mode": mode,
            "question": p.question,
            "history_messages": len(p.history),
            "rewritten_query": p.query,
            "contexts_provided": p.contexts_provided,
            "retrieved": [{"chunk_id": c.chunk.chunk_id, "score": round(c.score, 6)} for c in p.retrieved],
            "context_chunk_ids": [c.chunk.chunk_id for c in p.used],
            "answer": answer,
            "citations": [c.chunk_id for c in citations],
            "model": resp.model,
            "llm_cache_hit": resp.cached,
            "usage": p.usage,
            "latency_ms": p.latency,
            "guard_events": events,
            "config": s.experiment_tag(),
        })
        return result


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)
