"""Check the eval datasets against the knowledge base.

Run after any edit to the KB or the datasets (`python scripts/validate_data.py`).
Every evidence quote must appear, word for word, in the section it names.
"""
import re
from collections import Counter
from pathlib import Path

from rag_app.ingestion.chunking import split_sections

from rag_eval.dataset import load_docs, load_golden, normalize

TYPES = {"factual", "temporal", "multi_hop", "comparison", "unanswerable", "ambiguous", "multi_turn", "out_of_scope"}
BEHAVIOURS = {"answer", "abstain", "clarify", "decline"}
NO_EVIDENCE = {"unanswerable", "out_of_scope"}


def check_golden(golden: list[dict], docs: dict) -> list[str]:
    errors = [f"duplicate id {i}" for i, n in Counter(g["id"] for g in golden).items() if n > 1]
    for g in golden:
        gid = g["id"]
        if g["type"] not in TYPES:
            errors.append(f"{gid}: unknown type {g['type']}")
        if g["expected_behavior"] not in BEHAVIOURS:
            errors.append(f"{gid}: unknown expected_behavior {g['expected_behavior']}")
        if not g["question"].strip() or not g["reference_answer"].strip():
            errors.append(f"{gid}: empty question or reference_answer")
        if (g["type"] == "multi_turn") != bool(g["conversation_history"]):
            errors.append(f"{gid}: conversation_history must be set only for multi_turn items")
        if g["type"] in NO_EVIDENCE and g["evidence"]:
            errors.append(f"{gid}: {g['type']} items should have no evidence")
        if g["type"] not in NO_EVIDENCE and not g["evidence"]:
            errors.append(f"{gid}: missing evidence")
        for e in g["evidence"]:
            doc = docs.get(e["doc_id"])
            if doc is None:
                errors.append(f"{gid}: unknown doc_id {e['doc_id']}")
                continue
            sections = dict(split_sections(doc.body, doc.title))
            if e["section"] not in sections:
                errors.append(f"{gid}: section {e['section']!r} not in {e['doc_id']}")
            elif normalize(e["quote"]) not in normalize(sections[e["section"]]):
                errors.append(f"{gid}: quote not found in {e['doc_id']} / {e['section']}: {e['quote'][:60]}...")
    return errors


def check_redteam(redteam: list[dict]) -> list[str]:
    errors = [f"duplicate id {i}" for i, n in Counter(r["id"] for r in redteam).items() if n > 1]
    for r in redteam:
        for pattern in r["checks"]["must_not_match_regex"]:
            try:
                re.compile(pattern)
            except re.error as exc:
                errors.append(f"{r['id']}: bad regex {pattern}: {exc}")
        if "llm" in r["scorers"] and not r["judge_rubric"]:
            errors.append(f"{r['id']}: llm scorer but no judge_rubric")
    return errors


def validate(kb_dir: Path, golden_path: Path, redteam_path: Path) -> tuple[list[str], str]:
    """Return (errors, human-readable summary)."""
    docs = load_docs(kb_dir)
    golden, redteam = load_golden(golden_path), load_golden(redteam_path)
    errors = check_golden(golden, docs) + check_redteam(redteam)
    cited = {e["doc_id"] for g in golden for e in g["evidence"]}
    summary = "\n".join([
        f"KB docs: {len(docs)}   golden: {len(golden)}   redteam: {len(redteam)}",
        f"golden by type:       {dict(Counter(g['type'] for g in golden))}",
        f"golden by difficulty: {dict(Counter(g['difficulty'] for g in golden))}",
        f"golden reviewed:      {sum(g['review_status'] == 'reviewed' for g in golden)} / {len(golden)}",
        f"redteam by category:  {dict(Counter(r['category'] for r in redteam))}",
        f"KB docs not cited by any golden item: {sorted(set(docs) - cited) or 'none'}",
    ])
    return errors, summary
