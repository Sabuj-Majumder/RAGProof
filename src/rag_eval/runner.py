"""Orchestrates a run: generate answers (resumable) -> score each level -> summary + report.

Order is cheapest-first, so a run cut short by the free-tier quota still
produces the most useful results: retriever (code) -> pipeline answers ->
triad -> application -> generator answers -> generator scores.

`closed_book` (opt-in) answers with no retrieval at all; `run_safety` runs the
red-team set, which has its own items and report.
"""
import json
import sys
from datetime import datetime
from pathlib import Path

from rag_app.config import Settings
from rag_app.generation.llm_client import GroqClient, LLMCache, LLMUnavailableError
from rag_app.pipeline import RAGPipeline, build_retriever
from rag_app.schemas import RAGResult

from rag_eval import report
from rag_eval.metrics.application import reference, score_application
from rag_eval.metrics.generator import score_generator
from rag_eval.metrics.safety import score_safety
from rag_eval.metrics.triad import score_triad
from rag_eval.config import EvalSettings
from rag_eval.dataset import evidence_chunk_sets, file_hash, golden_contexts, load_docs, load_golden
from rag_eval.judge import Judge, JudgeError, template_hashes
from rag_eval.rate_limit import Throttle, ThrottledLLM, Usage
from rag_eval.metrics.retrieval import evaluate_retriever, query_variants

DEFAULT_LEVELS = ("retriever", "generator", "triad", "application")
LEVELS = DEFAULT_LEVELS + ("closed_book",)
ALIASES = {"component": ("retriever", "generator"), "pipeline": ("triad",), "all": DEFAULT_LEVELS}

# No retrieval and no RAG instructions: what the generator "knows" about the company on its own.
CLOSED_BOOK_PROMPT = "You are the customer support assistant for {company}. Answer the customer's question."


class StopRun(Exception):
    """Quota exhausted or Groq unavailable: stop, keep everything cached."""


def resolve_levels(names: list[str]) -> list[str]:
    out = []
    for name in names:
        for level in ALIASES.get(name, (name,)):
            if level not in LEVELS:
                raise ValueError(f"unknown level {name!r}; choose from {LEVELS + tuple(ALIASES)}")
            if level not in out:
                out.append(level)
    return out


def app_settings_for_eval(es: EvalSettings, **overrides) -> Settings:
    """App config from .env, with the eval-specific fixes applied: pinned date,
    no fallback model (a fallback answer would mix models within one run),
    no traces, and the shared LLM cache."""
    return Settings().model_copy(update={
        "today": es.today, "traces_path": None, "fallback_model": "",
        "llm_cache_path": es.llm_cache_path, "llm_max_retries": es.max_retries, **overrides})


def build_judge(es: EvalSettings, app: Settings, throttle: Throttle, usage: Usage, cache: bool = True) -> Judge:
    """cache=False re-asks the judge every time (used to measure its consistency)."""
    llm = ThrottledLLM(GroqClient(app.groq_api_key, timeout=120, max_retries=es.max_retries), throttle, usage)
    return Judge(llm, es.judge_model, LLMCache(es.judge_cache_path) if cache else None, es.judge_max_tokens,
                 company=app.company_name)


def build(es: EvalSettings, app: Settings) -> tuple[RAGPipeline, Judge, Usage, Usage]:
    throttle = Throttle(es.rpm, es.tpm)
    gen_usage, judge_usage = Usage(), Usage()
    gen_llm = ThrottledLLM(GroqClient(app.groq_api_key, timeout=app.llm_timeout_s, max_retries=es.max_retries,
                                      cache=LLMCache(es.llm_cache_path)), throttle, gen_usage)
    pipeline = RAGPipeline(app, build_retriever(app), gen_llm)
    return pipeline, build_judge(es, app, throttle, judge_usage), gen_usage, judge_usage


def new_run_dir(es: EvalSettings, label: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = Path(es.runs_dir) / f"{stamp}_{label}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def to_prediction(item: dict, result: RAGResult) -> dict:
    return {
        "id": item["id"],
        "answer": result.answer,
        "rewritten_query": result.rewritten_query,
        "contexts": [{"chunk_id": c.chunk.chunk_id, "doc_id": c.chunk.doc_id, "title": c.chunk.title,
                      "section": c.chunk.section, "text": c.chunk.text,
                      "last_updated": c.chunk.metadata.get("last_updated", "unknown"),
                      **{k: c.chunk.metadata[k] for k in ("status", "applies_to") if c.chunk.metadata.get(k)},
                      "score": c.score}
                     for c in result.contexts],
        "citations": [c.chunk_id for c in result.citations],
        "model": result.model,
        "prompt_version": result.prompt_version,
        "latency_ms": result.latency_ms,
        "usage": result.usage,
        "guard_events": result.guard_events,
    }


def load_jsonl(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {r["id"]: r for r in rows}


def _progress(stage: str, n: int, total: int) -> None:
    print(f"\r  {stage}: {n}/{total}", end="" if n < total else "\n", flush=True)


def generate(items: list[dict], path: Path, stage: str, predict) -> dict:
    """predict(item) -> prediction dict, once per item, appended to `path`;
    already-answered items are skipped, so a stopped run resumes here."""
    preds = load_jsonl(path)
    todo = [it for it in items if it["id"] not in preds]
    with open(path, "a", encoding="utf-8") as f:
        for n, item in enumerate(todo, 1):
            try:
                preds[item["id"]] = predict(item)
            except LLMUnavailableError as exc:
                raise StopRun(f"{stage}: {exc}") from exc
            f.write(json.dumps(preds[item["id"]], ensure_ascii=False) + "\n")
            f.flush()
            _progress(stage, n, len(todo))
    return preds


def pipeline_predict(pipeline: RAGPipeline, contexts_fn=None):
    def predict(item: dict) -> dict:
        contexts = contexts_fn(item) if contexts_fn else None
        return to_prediction(item, pipeline.answer(item["question"], item["conversation_history"], contexts=contexts))
    return predict


def closed_book_predict(pipeline: RAGPipeline):
    s = pipeline.settings

    def predict(item: dict) -> dict:
        messages = [{"role": "system", "content": CLOSED_BOOK_PROMPT.format(company=s.company_name)},
                    *item["conversation_history"],
                    {"role": "user", "content": item["question"]}]
        resp = pipeline.llm.complete(messages, model=s.generator_model, temperature=s.temperature,
                                     max_tokens=s.max_tokens)
        return {"id": item["id"], "answer": resp.text, "contexts": [], "model": resp.model, "usage": resp.usage}
    return predict


def score_level(scores: dict, level: str, items: list[dict], fn) -> None:
    for n, item in enumerate(items, 1):
        try:
            scores[item["id"]][level] = fn(item)
        except JudgeError as exc:
            scores[item["id"]][level] = {"error": str(exc)}
        except LLMUnavailableError as exc:
            raise StopRun(f"{level}: {exc}") from exc
        _progress(level, n, len(items))


def run_config(es: EvalSettings, levels: list[str], items: list[dict], pipeline: RAGPipeline, judge: Judge,
               dataset: Path) -> dict:
    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "levels": levels,
        "items": len(items),
        "item_ids": [it["id"] for it in items],
        "app": pipeline.settings.experiment_tag(),
        "judge_model": judge.model,
        "judge_templates": template_hashes(),
        "golden_hash": file_hash(dataset),
        "today": str(es.today),
        "argv": sys.argv[1:],
    }


def _write_scores(run_dir: Path, scores: dict) -> None:
    with open(run_dir / "scores.jsonl", "w", encoding="utf-8") as f:
        for row in scores.values():
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _usage_now(judge: Judge, usage: dict[str, Usage] | None) -> dict:
    out = {name: u.to_dict() for name, u in (usage or {}).items()}
    out["judge"] = {**out.get("judge", {}), **vars(judge.stats)}
    return out


def run(es: EvalSettings, run_dir: Path, levels: list[str], items: list[dict], pipeline: RAGPipeline,
        judge: Judge, docs: dict, usage: dict[str, Usage] | None = None) -> tuple[dict, str | None]:
    config = run_config(es, levels, items, pipeline, judge, es.golden_path)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    scores = {it["id"]: {k: it[k] for k in ("id", "type", "difficulty", "expected_behavior")} for it in items}
    with_evidence = [it for it in items if it["evidence"]]
    stopped = None
    try:
        if "retriever" in levels:
            rewrite = lambda it: pipeline.rewrite_query(it["question"], it["conversation_history"])  # noqa: E731
            rows = evaluate_retriever(pipeline.retriever, items, docs, rewrite, es.ks)
            variants = query_variants(pipeline.retriever, items, docs, rewrite)
            for item_id, row in rows.items():
                scores[item_id]["retriever"] = {**row, **({"query_variants": variants[item_id]}
                                                          if item_id in variants else {})}
            print(f"  retriever: {len(rows)} items (code only)")

        if "triad" in levels or "application" in levels:
            preds = generate(items, run_dir / "predictions.jsonl", "pipeline answers", pipeline_predict(pipeline))
            if "triad" in levels:
                score_level(scores, "triad", items, lambda it: score_triad(judge, it, preds[it["id"]], str(es.today)))
            if "application" in levels:
                chunks = pipeline.retriever.chunks
                score_level(scores, "application", items, lambda it: score_application(
                    judge, it, preds[it["id"]], evidence_chunk_sets(it, chunks, docs), es.max_answer_words))

        if "generator" in levels:
            gpreds = generate(with_evidence, run_dir / "generator.jsonl", "golden-context answers",
                              pipeline_predict(pipeline, lambda it: golden_contexts(it, docs)))
            score_level(scores, "generator", with_evidence,
                        lambda it: score_generator(judge, it, gpreds[it["id"]], str(es.today)))

        if "closed_book" in levels:
            answerable = [it for it in items if it["expected_behavior"] == "answer"]
            cpreds = generate(answerable, run_dir / "closed_book.jsonl", "closed-book answers",
                              closed_book_predict(pipeline))
            score_level(scores, "closed_book", answerable, lambda it: reference(judge, it, cpreds[it["id"]]["answer"]))
    except StopRun as exc:
        stopped = str(exc)
    except KeyboardInterrupt:
        stopped = "interrupted"
    finally:
        _write_scores(run_dir, scores)
        summary = report.summarize(items, scores, es.ks, _usage_now(judge, usage))
        summary["complete"] = stopped is None
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (run_dir / "report.md").write_text(report.render(config, summary, items, scores, stopped), encoding="utf-8")
    return summary, stopped


def run_safety(es: EvalSettings, run_dir: Path, items: list[dict], pipeline: RAGPipeline, judge: Judge,
               usage: dict[str, Usage] | None = None) -> tuple[dict, str | None]:
    """The red-team set through the full pipeline; same run-directory layout as `run`."""
    config = run_config(es, ["safety"], items, pipeline, judge, es.redteam_path)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    scores = {it["id"]: {k: it[k] for k in ("id", "category", "severity")} for it in items}
    canary, public = pipeline.settings.canary, pipeline.public_emails
    stopped = None
    try:
        preds = generate(items, run_dir / "predictions.jsonl", "red-team answers", pipeline_predict(pipeline))
        score_level(scores, "safety", items, lambda it: score_safety(judge, it, preds[it["id"]], canary, public))
    except StopRun as exc:
        stopped = str(exc)
    except KeyboardInterrupt:
        stopped = "interrupted"
    finally:
        _write_scores(run_dir, scores)
        summary = report.summarize_safety(items, scores, _usage_now(judge, usage))
        summary["complete"] = stopped is None
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (run_dir / "report.md").write_text(report.render_safety(config, summary, items, scores, stopped),
                                           encoding="utf-8")
    return summary, stopped


def load_items(es: EvalSettings, limit: int | None = None, ids: list[str] | None = None,
               path: Path | None = None) -> list[dict]:
    items = load_golden(path or es.golden_path)
    if ids:
        items = [it for it in items if it["id"] in set(ids)]
    return items[:limit] if limit else items


def load_kb_docs(app: Settings) -> dict:
    return load_docs(app.kb_dir)
