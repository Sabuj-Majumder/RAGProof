"""Shared pytest fixtures. Test doubles live in helpers.py."""
from pathlib import Path

import pytest

from rag_app.config import Settings
from rag_app.ingestion.chunking import chunk_documents
from rag_app.ingestion.loader import load_documents
from rag_app.pipeline import RAGPipeline
from rag_app.retrieval.retriever import Retriever

from helpers import KB_DIR, FakeLLM, HashEmbedder, OverlapReranker


@pytest.fixture(scope="session")
def docs():
    return load_documents(KB_DIR, include_internal=False)


@pytest.fixture(scope="session")
def chunks(docs):
    return chunk_documents(docs, "markdown", 1000)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(_env_file=None, groq_api_key="test", kb_dir=KB_DIR, index_dir=tmp_path / "index",
                    traces_path=tmp_path / "traces.jsonl", llm_cache_path=None, today="2026-11-04")


@pytest.fixture
def retriever(chunks):
    embedder = HashEmbedder()
    vectors = embedder.embed_documents([c.embed_text for c in chunks])
    return Retriever(chunks, vectors, embedder, mode="hybrid", candidate_k=20, top_k=5,
                     reranker=OverlapReranker())


@pytest.fixture
def make_pipeline(settings, retriever):
    def _make(llm=None, **overrides):
        s = settings.model_copy(update=overrides)
        return RAGPipeline(s, retriever, llm or FakeLLM())
    return _make
