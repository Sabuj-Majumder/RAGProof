import json

import pytest
from fastapi.testclient import TestClient

from rag_app.api import create_app
from rag_app.generation.llm_client import LLMUnavailableError

from helpers import FakeLLM


@pytest.fixture
def client_for(make_pipeline):
    def _client(llm=None):
        return TestClient(create_app(make_pipeline(llm)))
    return _client


def test_health(client_for):
    with client_for() as client:
        body = client.get("/health").json()
    assert body["status"] == "ok" and body["chunks"] > 0


def test_chat(client_for):
    with client_for(FakeLLM(["Annual plans get a full refund within 30 days [S1]."])) as client:
        resp = client.post("/chat", json={"question": "refund on annual?", "include_contexts": True})
    body = resp.json()
    assert resp.status_code == 200
    assert body["citations"][0]["marker"] == "S1" and body["contexts"]


def test_chat_rejects_bad_input(client_for):
    with client_for() as client:
        assert client.post("/chat", json={"question": ""}).status_code == 422
        assert client.post("/chat", json={"question": "x" * 2500}).status_code == 422
        bad_role = {"question": "hi", "history": [{"role": "system", "content": "x"}]}
        assert client.post("/chat", json=bad_role).status_code == 422


def test_chat_503_when_llm_down(client_for):
    with client_for(FakeLLM([LLMUnavailableError("429")])) as client:
        assert client.post("/chat", json={"question": "refund?"}).status_code == 503


def test_stream_sse(client_for):
    with client_for(FakeLLM(["Plus allows up to 10 guests [S1]."])) as client:
        with client.stream("POST", "/chat/stream", json={"question": "guests?"}) as resp:
            raw = "".join(resp.iter_text())
    events = [json.loads(block.split("data: ", 1)[1]) for block in raw.strip().split("\n\n")]
    assert events[0]["type"] == "start" and events[-1]["type"] == "done"
    assert "".join(e["text"] for e in events if e["type"] == "token") == events[-1]["result"]["answer"]
