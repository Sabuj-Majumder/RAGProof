"""Test doubles and paths shared by all tests: deterministic embedder, reranker
and LLM. No network, no model downloads."""
import hashlib
import re

import numpy as np

from rag_app.config import PROJECT_ROOT
from rag_app.generation.llm_client import LLMResponse

KB_DIR = PROJECT_ROOT / "data" / "knowledge_base"
GOLDEN = PROJECT_ROOT / "data" / "eval" / "golden.jsonl"
REDTEAM = PROJECT_ROOT / "data" / "eval" / "redteam.jsonl"


class HashEmbedder:
    """Bag-of-words hashed into 512 dims, L2-normalised."""

    dim = 512

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)


class OverlapReranker:
    def score(self, query, texts):
        q = set(re.findall(r"[a-z0-9]+", query.lower()))
        return [len(q & set(re.findall(r"[a-z0-9]+", t.lower()))) / (len(q) or 1) for t in texts]


class FakeLLM:
    """Returns scripted replies in order (or a default), records every call."""

    def __init__(self, replies=None, default="Monthly plans are non-refundable [S1]."):
        self.replies = list(replies or [])
        self.default = default
        self.calls: list[dict] = []

    def _next(self, messages, model):
        self.calls.append({"messages": messages, "model": model})
        return self.replies.pop(0) if self.replies else self.default

    def complete(self, messages, *, model, temperature, max_tokens):
        text = self._next(messages, model)
        if isinstance(text, Exception):
            raise text
        return LLMResponse(text=text, model=model, usage={"prompt_tokens": 10, "completion_tokens": 5})

    def stream(self, messages, *, model, temperature, max_tokens):
        text = self._next(messages, model)
        for i in range(0, len(text), 7):  # awkward 7-char deltas to exercise the stream guard
            yield text[i:i + 7]
        yield LLMResponse(text=text, model=model, usage={"completion_tokens": 5})
