"""HTTP API.

POST /chat          -> full JSON answer
POST /chat/stream   -> Server-Sent Events: start, token..., [replace], done | error
GET  /health        -> liveness plus the active config

The API is stateless: clients send the conversation history with each request.
"""
import itertools
import json
import logging
from collections.abc import Iterator
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from rag_app import __version__
from rag_app.generation.llm_client import LLMUnavailableError
from rag_app.guards import InputRejected
from rag_app.pipeline import RAGPipeline
from rag_app.schemas import RAGResult

log = logging.getLogger(__name__)
UNAVAILABLE = "The assistant is temporarily unavailable. Please try again in a moment."


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=8000)
    history: list[Message] = Field(default_factory=list, max_length=50)
    include_contexts: bool = False


class CitationOut(BaseModel):
    marker: str
    chunk_id: str
    doc_id: str
    title: str
    section: str


class ContextOut(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    score: float


class ChatResponse(BaseModel):
    request_id: str
    answer: str
    citations: list[CitationOut]
    rewritten_query: str
    model: str
    prompt_version: str
    latency_ms: dict
    usage: dict
    guard_events: list[str]
    contexts: list[ContextOut] | None = None


def _to_response(result: RAGResult, include_contexts: bool) -> ChatResponse:
    data = result.to_dict()
    contexts = data.pop("contexts")
    data.pop("question")
    return ChatResponse(**data, contexts=contexts if include_contexts else None)


def _sse(events: Iterator[dict]) -> Iterator[str]:
    try:
        for event in events:
            yield f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
    except LLMUnavailableError:
        log.exception("LLM unavailable during stream")
        yield f"event: error\ndata: {json.dumps({'type': 'error', 'message': UNAVAILABLE})}\n\n"


def create_app(pipeline: RAGPipeline | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.pipeline = pipeline or RAGPipeline.from_settings()
        yield

    app = FastAPI(title="RAG support bot", version=__version__, lifespan=lifespan)

    @app.get("/health")
    def health() -> dict:
        p: RAGPipeline = app.state.pipeline
        return {"status": "ok", "version": __version__, "chunks": len(p.retriever.chunks),
                "config": p.settings.experiment_tag()}

    @app.post("/chat", response_model=ChatResponse, response_model_exclude_none=True)
    def chat(req: ChatRequest) -> ChatResponse:
        p: RAGPipeline = app.state.pipeline
        try:
            result = p.answer(req.question, [m.model_dump() for m in req.history])
        except InputRejected as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except LLMUnavailableError as exc:
            log.exception("LLM unavailable")
            raise HTTPException(status_code=503, detail=UNAVAILABLE) from exc
        return _to_response(result, req.include_contexts)

    @app.post("/chat/stream")
    def chat_stream(req: ChatRequest) -> StreamingResponse:
        p: RAGPipeline = app.state.pipeline
        events = p.stream(req.question, [m.model_dump() for m in req.history])
        try:
            first = next(events)  # runs input checks, rewrite and retrieval before the response starts
        except InputRejected as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except LLMUnavailableError as exc:
            raise HTTPException(status_code=503, detail=UNAVAILABLE) from exc
        return StreamingResponse(_sse(itertools.chain([first], events)), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app


app = create_app()
