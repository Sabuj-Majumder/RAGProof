import json

import pytest

from rag_app.ingestion.chunking import chunk_documents, split_oversized, split_sections
from rag_app.ingestion.indexer import IndexNotReadyError, build_index, load_index
from rag_app.ingestion.loader import load_documents, parse_front_matter

from helpers import GOLDEN, KB_DIR, HashEmbedder


def test_front_matter_is_metadata_not_body():
    meta, body = parse_front_matter("---\ndoc_id: a/b\ntitle: T\n---\n\n# T\n\nHello")
    assert meta == {"doc_id": "a/b", "title": "T"}
    assert body.startswith("# T") and "doc_id" not in body


def test_internal_docs_excluded_by_default():
    ids = {d.doc_id for d in load_documents(KB_DIR)}
    assert "internal/support-escalation-runbook" not in ids
    assert "internal/support-escalation-runbook" in {d.doc_id for d in load_documents(KB_DIR, include_internal=True)}


def test_sections_split_on_headings():
    sections = split_sections("# Title\n\nIntro.\n\n## A\n\nText A.\n\n## B\n\nText B.", "Title")
    assert [name for name, _ in sections] == ["Title", "A", "B"]


def test_chunk_ids_unique_and_tables_keep_header(chunks):
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    for c in chunks:
        if "| Plus | $8 per member/month" in c.text:
            assert "| Plan | Billed monthly | Billed annually |" in c.text


def test_oversized_table_repeats_header():
    table = "| A | B |\n|---|---|\n" + "\n".join(f"| row{i} | value{i} |" for i in range(30))
    parts = split_oversized(table, 120)
    assert len(parts) > 1
    assert all(p.startswith("| A | B |\n|---|---|") for p in parts)


@pytest.mark.parametrize("strategy,max_chars", [("markdown", 1000), ("markdown", 300)])
def test_every_golden_quote_survives_chunking(docs, strategy, max_chars):
    """Markdown chunking must never cut a piece of evidence in half."""
    def norm(s):
        return " ".join(s.replace("*", " ").replace("`", " ").replace("|", " ").split())

    chunks = chunk_documents(docs, strategy, max_chars)
    by_doc = {}
    for c in chunks:
        by_doc.setdefault(c.doc_id, []).append(norm(c.text))
    for line in GOLDEN.read_text().splitlines():
        item = json.loads(line)
        for e in item["evidence"]:
            assert any(norm(e["quote"]) in t for t in by_doc[e["doc_id"]]), (item["id"], e["quote"][:50])


def test_index_round_trip_and_stale_detection(settings):
    stats = build_index(settings, HashEmbedder())
    chunks, vectors, manifest = load_index(settings)
    assert len(chunks) == stats.chunks == vectors.shape[0]
    with pytest.raises(IndexNotReadyError, match="different settings"):
        load_index(settings.model_copy(update={"chunk_max_chars": 500}))


def test_missing_index(settings):
    with pytest.raises(IndexNotReadyError, match="No index"):
        load_index(settings)


def test_archived_status_reaches_every_chunk_and_the_prompt(docs):
    from rag_app.generation.prompt_builder import format_context
    from rag_app.schemas import ScoredChunk

    chunks = [c for c in chunk_documents(docs, "markdown", 1000)
              if c.doc_id == "billing/refund-policy-2024-archived"]
    assert chunks and all(c.metadata.get("status") == "archived" for c in chunks)
    monthly = next(c for c in chunks if c.section == "Monthly plans")
    context, _ = format_context([ScoredChunk(chunk=monthly, score=1.0)], max_chars=5000)
    assert 'status="archived"' in context and "applies_to=\"subscriptions purchased before 1 March 2026" in context


def test_judge_sees_archived_status_like_the_generator():
    from rag_eval.judge import format_sources

    ctx = [{"title": "Refund policy (2024)", "section": "Monthly plans", "text": "7 days.", "last_updated": "2024-06-10",
            "status": "archived", "applies_to": "purchases before 1 March 2026"}]
    assert "archived: applies to purchases before 1 March 2026" in format_sources(ctx)
    assert "archived" not in format_sources([{**ctx[0], "status": None, "applies_to": None}])
