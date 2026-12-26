"""Operational metrics, measured the way a user experiences them: streamed
answers, one request at a time, no LLM cache, no client-side throttle.

`scripts/eval_run.py` can't measure latency: its LLM calls are cached and wait
on the free-tier throttle, and both distort timings. Here every call is real,
and a pause between requests keeps us under the rate limit instead.

Per stage (rewrite, retrieve, rerank, ttft, generate, total): p50, p95 and max.
Plus tokens per query and the error rate. With ~20 requests p95 is rough and
p99 would be meaningless, so it isn't reported. These are single-user numbers;
latency under concurrent load is the load test's job (Phase 3).
"""
import time
from math import ceil

from rag_app.pipeline import RAGPipeline

from rag_eval.report import _table


def percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile (q in 0-100)."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, ceil(q / 100 * len(ordered)) - 1)]


def measure(pipeline: RAGPipeline, items: list[dict], pause_s: float = 15.0, progress=None) -> tuple[list, dict]:
    rows = []
    for n, item in enumerate(items, 1):
        row = {"id": item["id"]}
        try:
            for event in pipeline.stream(item["question"], item["conversation_history"]):
                if event["type"] == "done":
                    result = event["result"]
                    row.update(latency_ms=result["latency_ms"], usage=result["usage"], answer=result["answer"])
        except Exception as exc:  # any failure counts towards the error rate
            row["error"] = f"{type(exc).__name__}: {exc}"[:300]
        rows.append(row)
        if progress:
            progress(n, len(items))
        if n < len(items):
            time.sleep(pause_s)
    return rows, summarize(rows)


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if "error" not in r]
    s = {"ops.n": len(rows), "ops.error_rate": round(1 - len(ok) / len(rows), 4) if rows else None}
    for stage in sorted({k for r in ok for k in r["latency_ms"]}):
        values = [r["latency_ms"][stage] for r in ok if stage in r["latency_ms"]]
        s[f"ops.{stage}_ms.n"] = len(values)
        s[f"ops.{stage}_ms.p50"] = percentile(values, 50)
        s[f"ops.{stage}_ms.p95"] = percentile(values, 95)
        s[f"ops.{stage}_ms.max"] = max(values)
    for kind in ("prompt_tokens", "completion_tokens"):
        per_query = [sum((u or {}).get(kind) or 0 for u in r["usage"].values()) for r in ok]
        s[f"ops.{kind}_per_query"] = round(sum(per_query) / len(per_query), 1) if per_query else None
    return s


def render(config: dict, s: dict, rows: list[dict]) -> str:
    app = config["app"]
    stages = [k[4:-7] for k in s if k.startswith("ops.") and k.endswith("_ms.p50")]
    order = ["rewrite", "retrieve", "rerank", "ttft", "generate", "total"]
    stages.sort(key=lambda st: order.index(st) if st in order else len(order))
    out = [f"# Ops report: {config['created_at']}", "",
           f"Generator `{app['generator_model']}`, retrieval `{app['retrieval_mode']}`"
           f"{' + rerank' if app['rerank_enabled'] else ''}. {s['ops.n']} streamed requests, one at a time, "
           f"{config['pause_s']} s apart, no cache. Single-user latency, not latency under load.", "",
           _table(["Stage (ms)", "n", "p50", "p95", "max"],
                  [[st, s[f"ops.{st}_ms.n"], s[f"ops.{st}_ms.p50"], s[f"ops.{st}_ms.p95"], s[f"ops.{st}_ms.max"]]
                   for st in stages]), "",
           _table(["Error rate", "Prompt tokens / query", "Completion tokens / query"],
                  [[s["ops.error_rate"], s["ops.prompt_tokens_per_query"], s["ops.completion_tokens_per_query"]]]),
           "", "`ttft` is time to first token, counted from the start of generation; time to first token for the "
           "user is roughly rewrite + retrieve + rerank + ttft.", ""]
    errors = [r for r in rows if "error" in r]
    if errors:
        out += ["**Errors**", "", _table(["Item", "Error"], [[r["id"], r["error"]] for r in errors]), ""]
    return "\n".join(out)
