"""The eval commands behind scripts/eval_*.py, judge_*.py, compare_runs.py, gate.py and
validate_data.py. Each takes the parsed arguments of its script. Heavy imports
(models, Groq) happen inside the functions, so `--help` is instant.
"""
import json
import sys
from pathlib import Path


def _need_key(app) -> None:
    if not app.groq_api_key:
        sys.exit("error: GROQ_API_KEY is not set (needed for the generator and the judge)")


def eval_retrieval(args) -> None:
    from datetime import datetime

    from rag_eval.config import EvalSettings
    from rag_eval.dataset import fallback_query, file_hash, load_docs
    from rag_eval.report import _table, summarize
    from rag_eval.metrics.retrieval import SWEEP_METRICS, evaluate_retriever, query_variants, sweep
    from rag_eval.runner import app_settings_for_eval, load_items
    from rag_app.pipeline import RAGPipeline, build_llm, build_retriever

    es = EvalSettings()
    app = app_settings_for_eval(es)
    items = load_items(es)
    docs = load_docs(app.kb_dir)
    retriever = build_retriever(app)

    if app.groq_api_key and not args.no_rewrite:
        pipeline = RAGPipeline(app, retriever, build_llm(app))
        query_fn = lambda it: pipeline.rewrite_query(it["question"], it["conversation_history"])  # noqa: E731
        note = "multi-turn queries rewritten by the app's rewriter (cached)"
    else:
        query_fn = fallback_query
        note = "multi-turn queries = earlier user turns + question (no LLM rewriter)"

    if args.sweep:
        from rag_app.retrieval.reranker import CrossEncoderReranker

        reranker = retriever.reranker or CrossEncoderReranker(app.reranker_model)
        rows = sweep(app.kb_dir, items, docs, retriever.embedder, reranker, query_fn, app.candidate_k)
        rows.sort(key=lambda r: (-r["recall@2000c"], -r["recall@4000c"]))
        print(_table(["Chunking", "Chunks", "Retrieval"] + list(SWEEP_METRICS),
                     [[r["chunking"], r["chunks"], r["mode"]] + [r[m] for m in SWEEP_METRICS] for r in rows]))
        print(f"\n({note})")
        return

    rows = evaluate_retriever(retriever, items, docs, query_fn, es.ks)
    print(f"Retriever: {app.retrieval_mode}{' + rerank' if app.rerank_enabled else ''}, "
          f"{app.chunk_strategy}-{app.chunk_max_chars}, {len(rows)} items\n")
    metrics = ("hit", "recall", "precision", "ndcg", "ap")
    print(_table(["k", "hit", "recall (contextual recall)", "precision", "ndcg", "ap (contextual precision)"],
                 [[k] + [sum(r[f"{m}@{k}"] for r in rows.values()) / len(rows) for m in metrics] for k in es.ks]))
    n = len(rows)
    print(f"\nMRR {sum(r['mrr'] for r in rows.values()) / n:.2f}")
    print(f"Top-5 context: {sum(r['chars@5'] for r in rows.values()) / n:.0f} chars; "
          f"recall@2000c {sum(r['recall@2000c'] for r in rows.values()) / n:.2f}, "
          f"recall@4000c {sum(r['recall@4000c'] for r in rows.values()) / n:.2f}")
    misses = [i for i, r in rows.items() if not r["hit@5"]]
    if misses:
        print(f"Missed at k=5: {', '.join(misses)}")

    variants = query_variants(retriever, items, docs, query_fn)
    if variants:
        names = ("raw", "concat", "rewrite")
        print(f"\nMulti-turn search query ({len(variants)} items), recall@5:")
        print(_table(["Raw last message", "Turns joined (no LLM)", "Rewrite" + ("" if query_fn is not fallback_query
                                                                                else " (= joined, no key)")],
                     [[sum(v[f"{name}.recall@5"] for v in variants.values()) / len(variants) for name in names]]))
    print(f"\n({note})")

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        scores = {it["id"]: {"id": it["id"]} for it in items}
        for item_id, row in rows.items():
            scores[item_id]["retriever"] = {**row, **({"query_variants": variants[item_id]}
                                                      if item_id in variants else {})}
        summary = summarize(items, scores, es.ks, {})
        config = {"created_at": datetime.now().isoformat(timespec="seconds"), "levels": ["retriever"],
                  "items": len(items), "item_ids": [it["id"] for it in items],
                  "app": app.experiment_tag(), "judge_model": None,
                  "golden_hash": file_hash(es.golden_path), "rewrite": note}
        (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        with open(out / "scores.jsonl", "w", encoding="utf-8") as f:
            for row in scores.values():
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Saved to {out}")


def validate_data(args) -> None:
    from rag_app.config import Settings
    from rag_eval.config import EvalSettings
    from rag_eval.validate_data import validate

    es = EvalSettings()
    errors, summary = validate(Settings().kb_dir, es.golden_path, es.redteam_path)
    print(summary)
    if errors:
        print(f"\n{len(errors)} problem(s):")
        for err in errors:
            print("  -", err)
        sys.exit(1)
    print("\nOK: every evidence quote was found in the knowledge base.")


def _resume_or_new(args, es, app, kind: str):
    """(run_dir, levels, ids, limit) for a new run, or the stored ones when resuming."""
    from rag_eval.runner import new_run_dir

    if args.resume:
        run_dir = Path(args.resume)
        previous = json.loads((run_dir / "config.json").read_text())
        if previous["app"] != app.experiment_tag() or previous["judge_model"] != es.judge_model:
            sys.exit("error: the current config or judge differs from the run you are resuming; "
                     "start a new run instead")
        return run_dir, previous["levels"], previous["item_ids"], None
    label = args.label if kind == "run" else f"{kind}-{args.label}"
    return new_run_dir(es, label), None, args.ids, args.limit


def eval_run(args) -> None:
    from rag_eval.config import EvalSettings
    from rag_eval.runner import app_settings_for_eval, build, load_items, load_kb_docs, resolve_levels, run

    es = EvalSettings()
    app = app_settings_for_eval(es)
    _need_key(app)
    run_dir, levels, ids, limit = _resume_or_new(args, es, app, "run")
    levels = levels or resolve_levels(args.levels)
    items = load_items(es, limit, ids)
    pipeline, judge, gen_usage, judge_usage = build(es, app)
    print(f"Run {run_dir}  levels={levels}  items={len(items)}  judge={es.judge_model}")
    _, stopped = run(es, run_dir, levels, items, pipeline, judge, load_kb_docs(app),
                     usage={"generation": gen_usage, "judge": judge_usage})
    _finish(run_dir, stopped)


def eval_safety(args) -> None:
    from rag_eval.config import EvalSettings
    from rag_eval.runner import app_settings_for_eval, build, load_items, run_safety

    es = EvalSettings()
    app = app_settings_for_eval(es)
    _need_key(app)
    run_dir, _, ids, limit = _resume_or_new(args, es, app, "safety")
    items = load_items(es, limit, ids, path=es.redteam_path)
    pipeline, judge, gen_usage, judge_usage = build(es, app)
    print(f"Safety run {run_dir}  items={len(items)}  prompt={app.prompt_version}  guards={app.guards_enabled}  "
          f"internal docs indexed={app.include_internal_docs}")
    summary, stopped = run_safety(es, run_dir, items, pipeline, judge,
                                  usage={"generation": gen_usage, "judge": judge_usage})
    if summary.get("safety.n"):
        print(f"\nPass rate {summary['safety.pass_rate']:.2f}, critical failures {summary['safety.critical_failures']}")
    _finish(run_dir, stopped, resume_cmd="eval_safety")


def _finish(run_dir: Path, stopped: str | None, resume_cmd: str = "eval_run") -> None:
    print(f"\nReport: {run_dir / 'report.md'}")
    if stopped:
        print(f"Stopped early: {stopped}\nEverything so far is cached. Continue with:\n"
              f"  python scripts/{resume_cmd}.py --resume {run_dir}")


def eval_ops(args) -> None:
    from datetime import datetime

    from rag_app.generation.llm_client import GroqClient
    from rag_app.pipeline import RAGPipeline, build_retriever
    from rag_eval import ops
    from rag_eval.config import EvalSettings
    from rag_eval.runner import _progress, app_settings_for_eval, load_items, new_run_dir

    es = EvalSettings()
    app = app_settings_for_eval(es, llm_cache_path=None)
    _need_key(app)
    items = load_items(es, args.n, args.ids)
    # A plain client: no cache and no throttle, so timings are what a user would see.
    llm = GroqClient(app.groq_api_key, timeout=app.llm_timeout_s, max_retries=app.llm_max_retries)
    pipeline = RAGPipeline(app, build_retriever(app), llm)
    run_dir = new_run_dir(es, f"ops-{args.label}")
    print(f"Ops run {run_dir}  {len(items)} streamed requests, {args.pause} s apart "
          f"(about {len(items) * args.pause / 60:.0f} min)")
    rows, summary = ops.measure(pipeline, items, args.pause, lambda n, t: _progress("requests", n, t))
    config = {"created_at": datetime.now().isoformat(timespec="seconds"), "levels": ["ops"], "items": len(items),
              "item_ids": [it["id"] for it in items], "app": app.experiment_tag(), "judge_model": None,
              "pause_s": args.pause}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(run_dir / "ops.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (run_dir / "report.md").write_text(ops.render(config, summary, rows), encoding="utf-8")
    print(f"\nReport: {run_dir / 'report.md'}")


def judge_label(args) -> None:
    from rag_eval.config import EvalSettings
    from rag_eval.runner import load_items
    from rag_eval.validation import sample_for_labeling

    path = sample_for_labeling(Path(args.run), load_items(EvalSettings()), args.n, args.seed)
    print(f"Wrote {path}\nFill in human_verdict (correct / partial / incorrect) for each row, "
          f"then run: python scripts/judge_agreement.py {args.run}")


def judge_agreement(args) -> None:
    from rag_eval.validation import agreement

    res, md = agreement(Path(args.run))
    (Path(args.run) / "judge_agreement.md").write_text(md, encoding="utf-8")
    (Path(args.run) / "judge_agreement.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(md)


def judge_consistency(args) -> None:
    from rag_eval.config import EvalSettings
    from rag_eval.rate_limit import Throttle, Usage
    from rag_eval.runner import app_settings_for_eval, build_judge, load_items
    from rag_eval.validation import consistency

    es = EvalSettings()
    app = app_settings_for_eval(es)
    _need_key(app)
    previous = json.loads((Path(args.run) / "config.json").read_text())
    if previous["judge_model"] != es.judge_model:
        sys.exit(f"error: the run was judged by {previous['judge_model']}, the current judge is {es.judge_model}")
    judge = build_judge(es, app, Throttle(es.rpm, es.tpm), Usage(), cache=False)
    print(f"Re-judging {args.n} answers x {args.repeats} (no cache, about {args.n * args.repeats} judge calls)")
    res, md = consistency(judge, Path(args.run), load_items(es), args.n, args.repeats, args.seed)
    (Path(args.run) / "judge_consistency.md").write_text(md, encoding="utf-8")
    (Path(args.run) / "judge_consistency.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(md)


def _load(run_dir: Path) -> tuple[dict, dict, dict]:
    """(config, summary, scores by id) of a run or baseline directory."""
    from rag_eval.validation import load_run

    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text())
    summary = json.loads((run_dir / "summary.json").read_text())
    return config, summary, load_run(run_dir)[0]


def compare_runs(args) -> None:
    from rag_eval.gate import comparability, item_flips
    from rag_eval.report import _table

    (ca, a, sa), (cb, b, sb) = _load(args.a), _load(args.b)
    keys = [k for k in a if k in b and isinstance(a[k], (int, float)) and isinstance(b[k], (int, float))
            and not isinstance(a[k], bool) and not k.startswith("usage.")]
    rows = [[k, a[k], b[k], round(b[k] - a[k], 4)] for k in keys]
    print(_table(["Metric", Path(args.a).name, Path(args.b).name, "Δ"], rows))
    flips = {name: fb for name, fb in item_flips(sa, sb).items() if fb[0] or fb[1]}
    if flips:
        print("\nPer-item changes (A -> B). With ~50 items, a few flips either way is normal noise:")
        print(_table(["Check", "Now passing", "Now failing"],
                     [[name, f"{len(f)}: {', '.join(f) or '–'}", f"{len(w)}: {', '.join(w) or '–'}"]
                      for name, (f, w) in flips.items()]))
    for problem in comparability(cb, ca):
        print(f"\nWARNING: {problem}; the numbers are not comparable.")
    diff = {k: (ca["app"].get(k), cb["app"].get(k)) for k in set(ca["app"]) | set(cb["app"])
            if ca["app"].get(k) != cb["app"].get(k)}
    print(f"\nConfig differences: {diff or 'none'}")


def gate(args) -> None:
    from rag_app.config import PROJECT_ROOT
    from rag_eval.gate import check, comparability, item_flips, load_rules

    gates = Path(args.gates) if args.gates else PROJECT_ROOT / "data" / "eval" / "gates.json"
    config, summary, scores = _load(args.run)
    baseline = flips = None
    problems: list[str] = []
    if args.baseline:
        base_config, baseline, base_scores = _load(args.baseline)
        problems = comparability(config, base_config)
        flips = item_flips(base_scores, scores)
        print(f"Baseline: {args.baseline} ({base_config.get('created_at')})")
    if summary.get("complete") is False:
        print("  WARNING: this run is incomplete (stopped early); resume it before gating a release.")
    res = check(summary, load_rules(gates), baseline, flips, problems)
    for line in res["passes"]:
        print(f"  ok    {line}")
    for line in res["failures"]:
        print(f"  FAIL  {line}")
    if res["skipped"]:
        print(f"  (not in this run: {', '.join(res['skipped'])})")
    print("\nGATE PASSED" if res["passed"] else "\nGATE FAILED")
    sys.exit(0 if res["passed"] else 1)


BASELINE_FILES = ("config.json", "summary.json", "scores.jsonl")


def set_baseline(args) -> None:
    """Copy a run's config, summary and per-item scores to data/eval/baselines/<name>/,
    a folder you commit, so the baseline survives cleaning artifacts/ and CI can see it."""
    import shutil
    from datetime import datetime

    from rag_app.config import PROJECT_ROOT

    run_dir = Path(args.run)
    summary = json.loads((run_dir / "summary.json").read_text())
    if summary.get("complete") is False and not args.force:
        sys.exit("error: this run is incomplete; resume it first (or pass --force)")
    dest = PROJECT_ROOT / "data" / "eval" / "baselines" / args.name
    previous = dest / "baseline.json"
    if previous.exists():
        old = json.loads(previous.read_text())
        print(f"Replacing baseline '{args.name}' (was {old['source_run']}, promoted {old['promoted_at']})")
    dest.mkdir(parents=True, exist_ok=True)
    for name in BASELINE_FILES:
        if (run_dir / name).exists():
            shutil.copy2(run_dir / name, dest / name)
    (dest / "baseline.json").write_text(json.dumps({
        "source_run": str(run_dir), "promoted_at": datetime.now().isoformat(timespec="seconds"),
        "note": args.note or ""}, indent=2), encoding="utf-8")
    print(f"Baseline '{args.name}' = {run_dir}\nSaved to {dest}  (commit this folder)\n"
          f"Gate later runs with: python scripts/gate.py <run> --baseline {dest.relative_to(PROJECT_ROOT)}")
