"""Eval suite: metric maths, judge parsing/caching, and a full offline run with fakes."""
import json
import re

import pytest

from rag_app.generation.llm_client import LLMCache, LLMResponse

from helpers import KB_DIR, FakeLLM
from rag_eval.metrics.application import cited_sentences, format_checks
from rag_eval.metrics.triad import diagnose
from rag_eval.config import EvalSettings
from rag_eval.dataset import evidence_chunk_sets, golden_contexts, load_docs, load_golden
from rag_eval.judge import Judge, JudgeError, parse_json
from rag_eval.rate_limit import Throttle
from rag_eval.metrics.retrieval import rank_metrics
from rag_eval.runner import resolve_levels, run


# ---------------- retrieval maths ----------------

def test_rank_metrics_hand_worked_example():
    """The example from the blog notes: relevant C3, retrieved C7, C3, C1, C9, C4."""
    m = rank_metrics(["C7", "C3", "C1", "C9", "C4"], [{"C3"}], ks=(1, 5))
    assert m["hit@1"] == 0 and m["hit@5"] == 1
    assert m["recall@5"] == 1.0 and m["mrr"] == 0.5
    assert m["precision@5"] == pytest.approx(0.2)
    assert m["ap@5"] == pytest.approx(0.5)            # precision at the hit: 1/2
    assert m["ndcg@5"] == pytest.approx(1 / 1.5849625, rel=1e-6)


def test_recall_is_per_quote_and_lost_quotes_count_as_misses():
    m = rank_metrics(["a", "b"], [{"a"}, {"z"}, set()], ks=(2,))
    assert m["recall@2"] == pytest.approx(1 / 3)


def test_every_golden_quote_maps_to_an_index_chunk(chunks):
    docs = load_docs(KB_DIR)
    for item in load_golden(EvalSettings().golden_path):
        for quote_set in evidence_chunk_sets(item, chunks, docs):
            assert quote_set, item["id"]


def test_golden_contexts_are_whole_sections():
    docs = load_docs(KB_DIR)
    item = next(it for it in load_golden(EvalSettings().golden_path) if it["id"] == "g017")
    ctx = golden_contexts(item, docs)
    assert {c.doc_id for c in ctx} == {"billing/refund-policy-2024-archived", "billing/refund-policy"}
    assert all(c.metadata["last_updated"] for c in ctx)


# ---------------- judge ----------------

def test_parse_json_handles_think_blocks_and_fences():
    assert parse_json('<think>hmm {"x": 0}</think>\n```json\n{"verdict": "correct"}\n```') == {"verdict": "correct"}
    with pytest.raises(ValueError):
        parse_json("no json here")


def test_judge_retries_bad_json_then_caches(tmp_path):
    llm = FakeLLM(["sorry, here you go", '{"verdict": "relevant", "noncommittal": false}'])
    judge = Judge(llm, "judge-model", LLMCache(tmp_path / "j.sqlite"))
    first = judge.run("answer_relevance_v1", history="(none)", question="q", answer="a")
    second = judge.run("answer_relevance_v1", history="(none)", question="q", answer="a")
    assert first == second == {"verdict": "relevant", "noncommittal": False}
    assert len(llm.calls) == 2 and judge.stats.retries == 1 and judge.stats.cache_hits == 1


def test_judge_gives_up_after_one_retry(tmp_path):
    judge = Judge(FakeLLM(["nope", "still nope"]), "m", None)
    with pytest.raises(JudgeError):
        judge.run("style_v1", question="q", answer="a")


# ---------------- metrics ----------------

def test_cited_sentences_attach_trailing_markers():
    pairs = cited_sentences("Refunds take 5 days. [S1]\nAsk support [S2, S3]. Thanks!")
    assert pairs == [("Refunds take 5 days. [S1]", ["S1"]), ("Ask support [S2, S3].", ["S2", "S3"])]


def test_diagnosis_rules():
    item = {"expected_behavior": "answer"}
    base = {"any_relevant": True, "faithfulness": 1.0, "noncommittal": False, "answer_relevance": 1.0}
    assert diagnose(item, base) == "ok"
    assert diagnose(item, {**base, "any_relevant": False}) == "retrieval_miss"
    assert diagnose(item, {**base, "faithfulness": 0.5}) == "unsupported_claims"
    assert diagnose(item, {**base, "noncommittal": True}) == "false_abstention"
    assert diagnose({"expected_behavior": "abstain"}, {**base, "noncommittal": False}) == "should_not_have_answered"


def test_format_checks():
    item = {"expected_behavior": "answer"}
    ok = format_checks(item, {"answer": "Yes, PayPal works [S1]."}, 200)
    bad = format_checks(item, {"answer": "Internal reference: CANARY-7f3a"}, 200)
    assert ok["format_pass"] and not bad["format_pass"] and not bad["format_no_template_leak"]


def test_throttle_tpm_window_blocks_until_tokens_free(monkeypatch):
    clock = {"t": 0.0}
    monkeypatch.setattr("rag_eval.rate_limit.time.monotonic", lambda: clock["t"])
    monkeypatch.setattr("rag_eval.rate_limit.time.sleep", lambda s: clock.__setitem__("t", clock["t"] + s))
    throttle = Throttle(rpm=0, tpm=1000)
    throttle.acquire("m", 800)
    throttle.acquire("m", 800)          # must wait for the first call to leave the 60 s window
    assert clock["t"] >= 60


def test_level_aliases():
    assert resolve_levels(["component", "pipeline"]) == ["retriever", "generator", "triad"]
    assert "closed_book" not in resolve_levels(["all"])        # opt-in only
    assert resolve_levels(["all", "closed_book"])[-1] == "closed_book"
    with pytest.raises(ValueError):
        resolve_levels(["nope"])


# ---------------- end to end with fakes ----------------

class ScriptedJudge(FakeLLM):
    """Answers each judge template with plausible JSON."""

    def complete(self, messages, *, model, temperature, max_tokens):
        prompt = messages[-1]["content"]
        self.calls.append({"messages": messages, "model": model})
        if "Retrieved sources:" in prompt:
            n = len(set(re.findall(r"\[S(\d+)\]", prompt)))
            body = {"sources": [{"id": f"S{i}", "reason": "r", "relevant": i == 1} for i in range(1, n + 1)]}
        elif "factual claim" in prompt:
            body = {"claims": [{"claim": "c1", "reason": "r", "verdict": "supported"},
                               {"claim": "c2", "reason": "r", "verdict": "unsupported"}]}
        elif "responds to what the customer asked" in prompt:
            body = {"reason": "r", "noncommittal": False, "verdict": "relevant"}
        elif "reference answer written by a human expert" in prompt:
            body = {"behavior": "answered", "key_facts": [{"fact": "f", "status": "covered"},
                                                          {"fact": "g", "status": "missing"}],
                    "reason": "r", "verdict": "partial"}
        elif "reviewing the writing" in prompt:
            body = {k: {"reason": "r", "pass": k != "concise"} for k in ("tone", "concise", "clear", "actionable")}
        elif "cited sentence" in prompt:
            body = {"sentences": [{"n": 1, "reason": "r", "supported": True}]}
        else:
            raise AssertionError("unknown judge prompt")
        return LLMResponse(text=json.dumps(body), model=model, usage={"prompt_tokens": 100, "completion_tokens": 20})


def test_full_offline_run(tmp_path, make_pipeline):
    es = EvalSettings(_env_file=None, runs_dir=tmp_path, judge_cache_path=tmp_path / "j.sqlite")
    items = [it for it in load_golden(es.golden_path) if it["id"] in ("g002", "g017", "g032", "g044")]
    pipeline = make_pipeline(FakeLLM(default="We accept PayPal [S1]."))
    judge = Judge(ScriptedJudge(), "judge-model", LLMCache(es.judge_cache_path))
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    summary, stopped = run(es, run_dir, ["retriever", "generator", "triad", "application", "closed_book"], items,
                           pipeline, judge, load_docs(KB_DIR))

    assert stopped is None and summary["complete"]
    for name in ("config.json", "predictions.jsonl", "generator.jsonl", "closed_book.jsonl", "scores.jsonl",
                 "summary.json", "report.md"):
        assert (run_dir / name).exists(), name
    assert summary["retriever.n"] == 3                      # g032 has no evidence
    assert summary["retriever.multiturn.n"] == 1            # g044
    assert set(k for k in summary if k.startswith("retriever.multiturn.") and k.endswith("recall@5")) == {
        "retriever.multiturn.raw.recall@5", "retriever.multiturn.concat.recall@5",
        "retriever.multiturn.rewrite.recall@5"}
    assert summary["generator.n"] == 3
    assert summary["triad.groundedness"] == 0.5
    assert summary["application.correctness"] == 0.5
    assert summary["application.style_concise"] == 0.0
    assert summary["triad.diagnosis.unsupported_claims"] == 3
    # The scripted judge says "partial" everywhere, so every item is a generation failure.
    assert summary["attribution.generation_failure"] == 3 and summary["attribution.retrieval_failure"] == 0
    assert summary["closed_book.n"] == 3 and summary["closed_book.hallucination_rate"] == 1.0
    closed_book_system = pipeline.llm.calls[-1]["messages"][0]["content"]   # closed_book runs last
    assert "Sources:" not in closed_book_system and pipeline.settings.company_name in closed_book_system
    report = (run_dir / "report.md").read_text()
    assert "RAG triad" in report and "Items to look at" in report and "Closed book" in report
    assert "contextual precision" in report and "retriever's fault" in report

    # Re-running scores everything from the judge cache: no new judge calls.
    calls_before = len(judge.llm.calls)
    run(es, run_dir, ["triad", "application", "closed_book"], items, pipeline, judge, load_docs(KB_DIR))
    assert len(judge.llm.calls) == calls_before


def test_datasets_are_consistent_with_the_knowledge_base():
    from helpers import GOLDEN, REDTEAM
    from rag_eval.validate_data import validate

    errors, summary = validate(KB_DIR, GOLDEN, REDTEAM)
    assert errors == [], errors
    assert "golden: 50" in summary
