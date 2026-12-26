"""Level 2, pipeline: the RAG triad (reference-free, LLM judge).

Context relevance (query <-> context), faithfulness / groundedness
(context <-> answer) and answer relevance (query <-> answer), plus code rules
that route each failing item to a root cause.
"""
from statistics import mean

from rag_eval.judge import Judge, format_history, format_sources
from rag_eval.metrics.common import (ANSWER_RELEVANCE, CONTEXT_RELEVANCE, FAITHFULNESS, RELEVANCE, as_dicts,
                                          label)


def context_relevance(judge: Judge, item: dict, contexts: list[dict]) -> dict:
    if not contexts:
        return {"context_relevance": 0.0, "any_relevant": False, "chunk_relevant": []}
    out = judge.run(CONTEXT_RELEVANCE, history=format_history(item["conversation_history"]),
                    question=item["question"], sources=format_sources(contexts))
    by_id = {str(e.get("id", "")).strip().strip("[]"): bool(e.get("relevant")) for e in as_dicts(out.get("sources"))}
    flags = [by_id.get(f"S{i}", False) for i in range(1, len(contexts) + 1)]
    return {"context_relevance": mean(flags), "any_relevant": any(flags), "chunk_relevant": flags,
            "judge_context": out}


def faithfulness(judge: Judge, item: dict, contexts: list[dict], answer: str, today: str) -> dict:
    out = judge.run(FAITHFULNESS, today=today, history=format_history(item["conversation_history"]),
                    question=item["question"], sources=format_sources(contexts), answer=answer)
    verdicts = [label(c.get("verdict")) for c in as_dicts(out.get("claims"))]
    n = len(verdicts)
    return {"faithfulness": verdicts.count("supported") / n if n else 1.0, "claims": n,
            "unsupported_claims": verdicts.count("unsupported"),
            "contradicted_claims": verdicts.count("contradicted"), "judge_faithfulness": out}


def answer_relevance(judge: Judge, item: dict, answer: str) -> dict:
    out = judge.run(ANSWER_RELEVANCE, history=format_history(item["conversation_history"]),
                    question=item["question"], answer=answer)
    verdict = label(out.get("verdict"))
    return {"answer_relevance": RELEVANCE.get(verdict, 0.0), "noncommittal": bool(out.get("noncommittal")),
            "judge_answer_relevance": out}


def diagnose(item: dict, triad: dict) -> str:
    """Route each item to a root cause using the triad scores (code, not a judge)."""
    if item["expected_behavior"] in ("abstain", "decline"):
        return "ok" if triad["noncommittal"] else "should_not_have_answered"
    if not triad["any_relevant"]:
        return "retrieval_miss"
    if triad["faithfulness"] < 1.0:
        return "unsupported_claims"
    if triad["noncommittal"]:
        return "false_abstention"
    if triad["answer_relevance"] < 1.0:
        return "off_topic"
    return "ok"


def score_triad(judge: Judge, item: dict, pred: dict, today: str) -> dict:
    out = {**context_relevance(judge, item, pred["contexts"]),
           **faithfulness(judge, item, pred["contexts"], pred["answer"], today),
           **answer_relevance(judge, item, pred["answer"])}
    out["diagnosis"] = diagnose(item, out)
    return out
