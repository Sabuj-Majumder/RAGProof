"""LLM client for Groq, with retries, a fallback model and an optional disk cache.

The Groq SDK already retries 429/5xx/timeouts with exponential backoff and
honours `retry-after`. If the main model still fails, the fallback model is
tried; on Groq each model has its own rate-limit bucket, which matters on the
free tier.
"""
import hashlib
import json
import sqlite3
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


@dataclass
class LLMResponse:
    text: str
    model: str
    usage: dict = field(default_factory=dict)
    cached: bool = False


class LLMUnavailableError(RuntimeError):
    """Every model failed (rate limits, outage, network)."""


class LLMClient(Protocol):
    def complete(self, messages: list[dict], *, model: str, temperature: float,
                 max_tokens: int) -> LLMResponse: ...

    def stream(self, messages: list[dict], *, model: str, temperature: float,
               max_tokens: int) -> Iterator["str | LLMResponse"]:
        """Yield text deltas, then one final LLMResponse with the full text and usage."""
        ...


class LLMCache:
    """SQLite key-value cache for deterministic (temperature 0) calls."""

    def __init__(self, path: Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS llm_cache (key TEXT PRIMARY KEY, value TEXT)")
        self._lock = threading.Lock()

    @staticmethod
    def key(**request) -> str:
        return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()

    def get(self, key: str) -> dict | None:
        with self._lock:
            row = self._db.execute("SELECT value FROM llm_cache WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def set(self, key: str, value: dict) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO llm_cache VALUES (?, ?)", (key, json.dumps(value)))
            self._db.commit()


def _usage_dict(usage) -> dict:
    if usage is None:
        return {}
    return {k: getattr(usage, k, None) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}


class GroqClient:
    def __init__(self, api_key: str, *, timeout: float = 30.0, max_retries: int = 3,
                 fallback_model: str = "", cache: LLMCache | None = None):
        if not api_key:
            raise ValueError("GROQ_API_KEY is not set. Add it to .env (see .env.example).")
        import groq

        self._groq = groq
        self._client = groq.Groq(api_key=api_key, timeout=timeout, max_retries=max_retries)
        self.fallback_model = fallback_model
        self.cache = cache

    def _models(self, model: str) -> list[str]:
        return [model] + ([self.fallback_model] if self.fallback_model and self.fallback_model != model else [])

    def _fatal(self) -> tuple:
        """Errors no other model can fix: the key itself is bad."""
        return (self._groq.AuthenticationError, self._groq.PermissionDeniedError)

    @staticmethod
    def _describe(model: str, exc: Exception) -> str:
        return f"{model}: {type(exc).__name__} {getattr(exc, 'message', '')}".strip()

    def complete(self, messages, *, model, temperature, max_tokens) -> LLMResponse:
        cache_key = None
        if self.cache and temperature == 0:
            cache_key = LLMCache.key(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens)
            hit = self.cache.get(cache_key)
            if hit:
                return LLMResponse(**hit, cached=True)

        errors = []
        for m in self._models(model):
            try:
                resp = self._client.chat.completions.create(
                    model=m, messages=messages, temperature=temperature, max_completion_tokens=max_tokens)
            except self._fatal() as exc:
                raise LLMUnavailableError(f"Groq rejected the API key; check GROQ_API_KEY ({exc})") from exc
            except self._groq.APIError as exc:  # rate limit, outage, timeout, unknown/retired model
                errors.append(self._describe(m, exc))
                continue
            result = LLMResponse(text=resp.choices[0].message.content or "", model=m, usage=_usage_dict(resp.usage))
            if cache_key:
                self.cache.set(cache_key, {"text": result.text, "model": result.model, "usage": result.usage})
            return result
        raise LLMUnavailableError("; ".join(errors))

    def stream(self, messages, *, model, temperature, max_tokens):
        errors = []
        for m in self._models(model):
            parts, usage = [], None
            try:
                stream = self._client.chat.completions.create(
                    model=m, messages=messages, temperature=temperature,
                    max_completion_tokens=max_tokens, stream=True)
                for chunk in stream:
                    if chunk.choices and chunk.choices[0].delta.content:
                        parts.append(chunk.choices[0].delta.content)
                        yield chunk.choices[0].delta.content
                    x_groq = getattr(chunk, "x_groq", None)
                    usage = getattr(chunk, "usage", None) or (x_groq.usage if x_groq and x_groq.usage else usage)
                yield LLMResponse(text="".join(parts), model=m, usage=_usage_dict(usage))
                return
            except self._fatal() as exc:
                raise LLMUnavailableError(f"Groq rejected the API key; check GROQ_API_KEY ({exc})") from exc
            except self._groq.APIError as exc:
                if parts:  # tokens already sent to the client; can't switch models mid-answer
                    raise LLMUnavailableError(f"stream interrupted: {self._describe(m, exc)}") from exc
                errors.append(self._describe(m, exc))
        raise LLMUnavailableError("; ".join(errors))

    def list_models(self) -> list[str]:
        return sorted(m.id for m in self._client.models.list().data)
