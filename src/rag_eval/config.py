"""Eval settings. Env vars use the EVAL_ prefix (EVAL_JUDGE_MODEL, EVAL_RPM, ...)."""
from datetime import date
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from rag_app.config import PROJECT_ROOT


class EvalSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", env_prefix="EVAL_", extra="ignore")

    # A different, larger model family than the generator, to avoid self-preference.
    # Never change it between runs you want to compare.
    judge_model: str = "openai/gpt-oss-120b"
    judge_max_tokens: int = 2048       # reasoning models spend tokens before the JSON
    rpm: int = 25                      # client-side throttle per model (Groq free tier)
    tpm: int = 7000                    # tokens/minute per model; Groq free tier allows 8000
    max_retries: int = 6               # SDK retries on 429/5xx (honours retry-after)

    # The golden questions use explicit dates; pin "today" so runs are comparable.
    today: date = date(2026, 11, 4)

    golden_path: Path = PROJECT_ROOT / "data" / "eval" / "golden.jsonl"
    redteam_path: Path = PROJECT_ROOT / "data" / "eval" / "redteam.jsonl"
    runs_dir: Path = PROJECT_ROOT / "artifacts" / "eval_runs"
    llm_cache_path: Path = PROJECT_ROOT / "artifacts" / "cache" / "llm.sqlite"
    judge_cache_path: Path = PROJECT_ROOT / "artifacts" / "cache" / "judge.sqlite"

    ks: tuple[int, ...] = (1, 3, 5, 10)
    max_answer_words: int = 200        # format check
