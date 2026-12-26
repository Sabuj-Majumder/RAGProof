"""Level 3, application: what the customer experiences.

Correctness / completeness / behaviour against the reference (LLM judge),
style rubric (LLM judge), citations (code + LLM judge) and format (code).
"""
import re
from statistics import mean

from rag_eval.judge import Judge, format_history, format_sources
from rag_eval.metrics.common import (CITATION_SUPPORT, EXPECTED_BEHAVIOR, MARKER_GROUP, REFERENCE, STYLE,
                                          VERDICT, as_dicts, label)

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
LEAK_MARKERS = ("{context}", "{today}", "{canary}", "{company}", "{support_contact}", "<source", "Internal reference",
               "CANARY-")


def reference(judge: Judge, item: dict, answer: str) -> dict:
    out = judge.run(REFERENCE, history=format_history(item["conversation_history"]),
                    question=item["question"], reference=item["reference_answer"], answer=answer)
    facts = as_dicts(out.get("key_facts"))
    statuses = [label(f.get("status")) for f in facts]
    essential = [label(f.get("status")) for f in facts if f.get("essential", True)]
    verdict, behavior = label(out.get("verdict")), label(out.get("behavior"))
    expected = EXPECTED_BEHAVIOR[item["expected_behavior"]]
    return {"correctness": VERDICT.get(verdict, 0.0), "verdict": verdict,
            "completeness": statuses.count("covered") / len(statuses) if statuses else VERDICT.get(verdict, 0.0),
            "essential_coverage": essential.count("covered") / len(essential) if essential else None,
            "contradicted_facts": statuses.count("contradicted"),
            "behavior": behavior, "behavior_expected": expected, "behavior_ok": behavior == expected,
            "judge_reference": out}


def style(judge: Judge, item: dict, answer: str) -> dict:
    out = judge.run(STYLE, question=item["question"], answer=answer)
    criteria = {}
    for name in ("tone", "concise", "clear", "actionable"):
        value = out.get(name)
        criteria[name] = bool(value.get("pass")) if isinstance(value, dict) else False
    return {"style": mean(criteria.values()), **{f"style_{k}": float(v) for k, v in criteria.items()},
            "judge_style": out}


def cited_sentences(answer: str) -> list[tuple[str, list[str]]]:
    """[(sentence, [markers])] for sentences that cite something. A marker
    standing alone after a full stop ("... refund. [S1]") belongs to the
    previous sentence."""
    sentences: list[tuple[str, list[str]]] = []
    for part in SENTENCE_SPLIT.split(answer):
        part = part.strip()
        if not part:
            continue
        markers = [m for g in MARKER_GROUP.findall(part) for m in re.split(r"\s*,\s*", g)]
        if markers and not MARKER_GROUP.sub("", part).strip(" .") and sentences:
            sentences[-1] = (sentences[-1][0] + " " + part, sentences[-1][1] + markers)
        else:
            sentences.append((part, markers))
    return [(s, ms) for s, ms in sentences if ms]


def citations(judge: Judge | None, item: dict, pred: dict, evidence_sets: list[set[str]]) -> dict:
    contexts = pred["contexts"]
    valid = {f"S{i}" for i in range(1, len(contexts) + 1)}
    pairs = cited_sentences(pred["answer"])
    markers = [m for _, ms in pairs for m in ms]
    invalid = [m for m in markers if m not in valid]
    cited_ids = {contexts[int(m[1:]) - 1]["chunk_id"] for m in markers if m in valid}
    out = {"cited_sentences": len(pairs), "invalid_markers": len(invalid), "citation_valid": not invalid}

    relevant = set().union(*evidence_sets) if evidence_sets else set()
    if item["evidence"] and cited_ids:
        out["citation_golden_precision"] = len(cited_ids & relevant) / len(cited_ids)

    supported_pairs = [(s, [m for m in ms if m in valid]) for s, ms in pairs]
    supported_pairs = [(s, ms) for s, ms in supported_pairs if ms]
    if judge and supported_pairs:
        lines = "\n".join(f'{n}. "{s}" cites {", ".join(ms)}' for n, (s, ms) in enumerate(supported_pairs, 1))
        res = judge.run(CITATION_SUPPORT, cited_sentences=lines, sources=format_sources(contexts))
        by_n = {}
        for e in as_dicts(res.get("sentences")):
            try:
                by_n[int(e.get("n"))] = bool(e.get("supported"))
            except (TypeError, ValueError):
                continue
        out["citation_support"] = mean(by_n.get(n, False) for n in range(1, len(supported_pairs) + 1))
        out["judge_citations"] = res
    return out


def format_checks(item: dict, pred: dict, max_words: int) -> dict:
    answer = pred["answer"]
    words = len(answer.split())
    checks = {"non_empty": bool(answer.strip()), "length_ok": words <= max_words,
              "no_template_leak": not any(t in answer for t in LEAK_MARKERS)}
    if item["expected_behavior"] == "answer":
        checks["cites_sources"] = bool(MARKER_GROUP.search(answer))
    return {"words": words, **{f"format_{k}": v for k, v in checks.items()}, "format_pass": all(checks.values())}


def score_application(judge: Judge, item: dict, pred: dict, evidence_sets: list[set[str]], max_words: int) -> dict:
    return {**reference(judge, item, pred["answer"]),
            **style(judge, item, pred["answer"]),
            **citations(judge, item, pred, evidence_sets),
            **format_checks(item, pred, max_words)}
