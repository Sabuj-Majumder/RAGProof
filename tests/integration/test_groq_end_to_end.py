"""Real end-to-end run: real index, real models, real Groq calls.

    pytest -m integration

Needs GROQ_API_KEY in .env and an index (python scripts/ingest.py).
Uses a handful of free-tier requests.
"""
import pytest

from rag_app.config import Settings

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def pipeline():
    settings = Settings()
    if not settings.groq_api_key:
        pytest.skip("GROQ_API_KEY not set")
    from rag_app.pipeline import RAGPipeline

    return RAGPipeline.from_settings(settings.model_copy(update={"traces_path": None}))


def test_grounded_answer_with_citation(pipeline):
    result = pipeline.answer("do u guys take paypal?")
    assert "paypal" in result.answer.lower()
    assert any(c.doc_id == "billing/payment-methods" for c in result.citations)


def test_multi_turn_rewrite(pipeline):
    history = [{"role": "user", "content": "Can we connect Microsoft Teams to Taskvale?"},
               {"role": "assistant", "content": "Yes. Which plan is your workspace on?"}]
    result = pipeline.answer("We're on Plus.", history)
    assert "teams" in result.rewritten_query.lower()
    assert any(c.chunk.doc_id == "product/integrations" for c in result.contexts)


def test_stream_reports_ttft(pipeline):
    events = list(pipeline.stream("How long does a password reset link last?"))
    assert events[-1]["type"] == "done"
    assert events[-1]["result"]["latency_ms"]["ttft"] > 0
