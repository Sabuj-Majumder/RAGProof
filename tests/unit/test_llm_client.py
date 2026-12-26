"""GroqClient error handling, fallback and cache, with the HTTP layer stubbed out."""
from types import SimpleNamespace

import groq
import httpx
import pytest

from rag_app.generation.llm_client import GroqClient, LLMCache, LLMUnavailableError


def _status_error(cls, code):
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    return cls(f"error {code}", response=httpx.Response(code, request=request), body=None)


def _ok(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
                           usage=SimpleNamespace(prompt_tokens=3, completion_tokens=2, total_tokens=5))


class StubCompletions:
    def __init__(self, behaviour):
        self.behaviour = behaviour  # model -> exception or text
        self.models_called = []

    def create(self, *, model, **kwargs):
        self.models_called.append(model)
        outcome = self.behaviour[model]
        if isinstance(outcome, Exception):
            raise outcome
        return _ok(outcome)


def _client(behaviour, fallback="", cache=None):
    client = GroqClient("gsk_test", fallback_model=fallback, cache=cache)
    stub = StubCompletions(behaviour)
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=stub))
    return client, stub


MSGS = [{"role": "user", "content": "hi"}]


def test_falls_back_when_model_is_rate_limited_or_retired():
    for error in (_status_error(groq.RateLimitError, 429), _status_error(groq.NotFoundError, 404)):
        client, stub = _client({"main": error, "backup": "hello"}, fallback="backup")
        resp = client.complete(MSGS, model="main", temperature=0, max_tokens=10)
        assert resp.text == "hello" and resp.model == "backup" and stub.models_called == ["main", "backup"]


def test_bad_key_fails_fast_without_fallback():
    client, stub = _client({"main": _status_error(groq.AuthenticationError, 401), "backup": "x"}, fallback="backup")
    with pytest.raises(LLMUnavailableError, match="GROQ_API_KEY"):
        client.complete(MSGS, model="main", temperature=0, max_tokens=10)
    assert stub.models_called == ["main"]


def test_all_models_failing_raises_unavailable():
    client, _ = _client({"main": _status_error(groq.InternalServerError, 500)})
    with pytest.raises(LLMUnavailableError, match="InternalServerError"):
        client.complete(MSGS, model="main", temperature=0, max_tokens=10)


def test_cache_skips_second_call(tmp_path):
    client, stub = _client({"main": "cached answer"}, cache=LLMCache(tmp_path / "c.sqlite"))
    first = client.complete(MSGS, model="main", temperature=0, max_tokens=10)
    second = client.complete(MSGS, model="main", temperature=0, max_tokens=10)
    assert not first.cached and second.cached and second.text == "cached answer"
    assert stub.models_called == ["main"]
