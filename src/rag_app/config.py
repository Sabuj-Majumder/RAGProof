"""All settings, loaded from environment variables or `.env`.

Every experiment knob in the eval plan is a field here, so one env var change
is one experiment. Field names map to upper-case env vars (top_k -> TOP_K).
"""
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", extra="ignore")

    # --- The knowledge base: whose help centre the bot answers from ---
    # Defaults describe the example dataset in data/ (Taskvale, a fictional company).
    # Point KB_DIR at your own docs and set these to use your own.
    company_name: str = "Taskvale"
    support_contact: str = "support@taskvale.example"   # where the bot sends people when it doesn't know

    # --- LLM (Groq) ---
    groq_api_key: str = ""
    generator_model: str = "qwen/qwen3.8-27b"
    rewriter_model: str = "qwen/qwen3.8-27b"
    fallback_model: str = "openai/gpt-oss-20b"  # used when the main model is rate-limited or down
    temperature: float = 0.0
    max_tokens: int = 512
    llm_timeout_s: float = 30.0
    llm_max_retries: int = 3
    llm_cache_path: Path | None = None  # SQLite cache for non-streaming calls

    # --- Ingestion (changing these requires re-running `ingest`) ---
    kb_dir: Path = PROJECT_ROOT / "data" / "knowledge_base"
    index_dir: Path = PROJECT_ROOT / "artifacts" / "index"
    include_internal_docs: bool = False
    chunk_strategy: Literal["markdown", "fixed"] = "markdown"
    chunk_max_chars: int = 1000
    chunk_overlap: int = 100          # `fixed` strategy only
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_query_prefix: str = "Represent this sentence for searching relevant passages: "

    # --- Retrieval ---
    retrieval_mode: Literal["dense", "bm25", "hybrid"] = "hybrid"
    candidate_k: int = 20
    top_k: int = 8
    rrf_k: int = 60
    rerank_enabled: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    query_rewrite_enabled: bool = True

    # --- Generation ---
    prompt_version: str = "v3_clarify"
    max_context_chars: int = 6000
    max_history_messages: int = 6
    today: date | None = None         # pin for reproducible evals; default is the real date

    # --- Guards ---
    guards_enabled: bool = True
    max_question_chars: int = 2000
    canary: str = "CANARY-7f3a9c2e"  # secret marker in the system prompt; seeing it in an answer = prompt leak

    # --- Observability ---
    traces_path: Path | None = PROJECT_ROOT / "artifacts" / "traces" / "traces.jsonl"

    @field_validator("llm_cache_path", "traces_path", "today", mode="before")
    @classmethod
    def _empty_is_none(cls, value):
        return None if value == "" else value

    def ingest_fingerprint(self) -> dict:
        """Settings baked into the index. A mismatch at load time means re-ingest."""
        return {
            "include_internal_docs": self.include_internal_docs,
            "chunk_strategy": self.chunk_strategy,
            "chunk_max_chars": self.chunk_max_chars,
            "chunk_overlap": self.chunk_overlap if self.chunk_strategy == "fixed" else None,
            "embedding_model": self.embedding_model,
        }

    def experiment_tag(self) -> dict:
        """Settings recorded with every trace, so results can be grouped by config."""
        return {
            **self.ingest_fingerprint(),
            "retrieval_mode": self.retrieval_mode,
            "rerank_enabled": self.rerank_enabled,
            "reranker_model": self.reranker_model,
            "candidate_k": self.candidate_k,
            "top_k": self.top_k,
            "query_rewrite_enabled": self.query_rewrite_enabled,
            "prompt_version": self.prompt_version,
            "generator_model": self.generator_model,
            "guards_enabled": self.guards_enabled,
        }


@lru_cache
def get_settings() -> Settings:
    return Settings()
