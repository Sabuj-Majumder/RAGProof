"""Rate-limited, usage-counting wrapper around any LLMClient.

Throttling is per model (Groq free-tier limits are per model) and skipped
for calls the inner client will answer from its cache.
"""
import threading
import time
from dataclasses import dataclass, field

from rag_app.generation.llm_client import LLMCache, LLMClient, LLMResponse


class Throttle:
    """Per-model pacing for free-tier limits: requests/minute and tokens/minute.

    Token use is estimated before a call (prompt chars / 3.5 + expected output)
    and replaced by the real count afterwards, over a sliding 60-second window.
    """

    def __init__(self, rpm: int, tpm: int = 0, expected_output_tokens: int = 600):
        self.interval = 60.0 / rpm if rpm > 0 else 0.0
        self.tpm = tpm
        self.expected_output = expected_output_tokens
        self._last: dict[str, float] = {}
        self._window: dict[str, list[list[float]]] = {}  # model -> [[time, tokens], ...]
        self._lock = threading.Lock()

    def estimate(self, messages: list[dict]) -> int:
        return int(sum(len(m["content"]) for m in messages) / 3.5) + self.expected_output

    def acquire(self, model: str, estimate: int) -> list[float] | None:
        """Block until the call fits both limits; returns a handle for settle()."""
        while True:
            with self._lock:
                now = time.monotonic()
                wait = self._last.get(model, -1e9) + self.interval - now
                window = self._window.setdefault(model, [])
                window[:] = [w for w in window if w[0] > now - 60]
                used = sum(w[1] for w in window)
                if self.tpm and window and used + estimate > self.tpm:
                    wait = max(wait, window[0][0] + 60 - now)
                if wait <= 0:
                    self._last[model] = now
                    if not self.tpm:
                        return None
                    entry = [now, float(estimate)]
                    window.append(entry)
                    return entry
            time.sleep(min(wait, 5.0))

    def settle(self, handle: list[float] | None, actual_tokens: int) -> None:
        if handle is not None and actual_tokens:
            with self._lock:
                handle[1] = float(actual_tokens)


@dataclass
class Usage:
    calls: int = 0
    cache_hits: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    by_model: dict = field(default_factory=dict)

    def add(self, resp: LLMResponse) -> None:
        if resp.cached:
            self.cache_hits += 1
            return
        self.calls += 1
        p = resp.usage.get("prompt_tokens") or 0
        c = resp.usage.get("completion_tokens") or 0
        self.prompt_tokens += p
        self.completion_tokens += c
        m = self.by_model.setdefault(resp.model, {"calls": 0, "tokens": 0})
        m["calls"] += 1
        m["tokens"] += p + c

    def to_dict(self) -> dict:
        return {"calls": self.calls, "cache_hits": self.cache_hits, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens, "by_model": self.by_model}


class ThrottledLLM:
    def __init__(self, inner: LLMClient, throttle: Throttle, usage: Usage | None = None):
        self.inner = inner
        self.throttle = throttle
        self.usage = usage or Usage()

    def _is_cached(self, messages, model, temperature, max_tokens) -> bool:
        cache: LLMCache | None = getattr(self.inner, "cache", None)
        if not cache or temperature != 0:
            return False
        key = LLMCache.key(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens)
        return cache.get(key) is not None

    def complete(self, messages, *, model, temperature, max_tokens) -> LLMResponse:
        handle = None
        if not self._is_cached(messages, model, temperature, max_tokens):
            handle = self.throttle.acquire(model, self.throttle.estimate(messages))
        resp = self.inner.complete(messages, model=model, temperature=temperature, max_tokens=max_tokens)
        if not resp.cached:
            self.throttle.settle(handle, resp.usage.get("total_tokens") or 0)
        self.usage.add(resp)
        return resp

    def stream(self, messages, *, model, temperature, max_tokens):
        handle = self.throttle.acquire(model, self.throttle.estimate(messages))
        for item in self.inner.stream(messages, model=model, temperature=temperature, max_tokens=max_tokens):
            if isinstance(item, LLMResponse):
                self.throttle.settle(handle, item.usage.get("total_tokens") or 0)
                self.usage.add(item)
            yield item
