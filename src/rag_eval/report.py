"""Aggregate per-item scores into a flat summary and a markdown report."""
from collections import Counter
from statistics import mean

from rag_eval.metrics.common import ANSWERABLE

TYPE_ORDER = ["factual", "temporal", "multi_hop", "comparison", "unanswerable", "ambiguous", "multi_turn",
              "out_of_scope"]


def _ok(level_row) -> bool:
    return isinstance(level_row, dict) and "error" not in level_row


def _rows(items, scores, level, where=lambda it: True):
    by_id = {it["id"]: it for it in items}
    return [(by_id[i], s[level]) for i, s in scores.items() if _ok(s.get(level)) and where(by_id[i])]


def _avg(values) -> float | None:
    values = [float(v) for v in values if v is not None]
    return round(mean(values), 4) if values else None


def summarize(items: list[dict], scores: dict, ks, usage: dict) -> dict:
    s: dict = {}
    answerable = lambda it: it["expected_behavior"] in ANSWERABLE  # noqa: E731

    rows = _rows(items, scores, "retriever")
    if rows:
        s["retriever.n"] = len(rows)
        names = ["mrr"] + [f"{m}@{k}" for m in ("hit", "recall", "precision", "ndcg", "ap") for k in ks]
        for name in names:
            s[f"retriever.{name}"] = _avg(r[name] for _, r in rows)
        for key in sorted({k for _, r in rows for k in r if k.startswith(("recall@", "chars@")) and k.endswith("c")}
                          | {k for _, r in rows for k in r if k.startswith("chars@")}):
            s[f"retriever.{key}"] = _avg(r[key] for _, r in rows)
        s["retriever.lost_quotes"] = sum(r["lost_quotes"] for _, r in rows)
        variants = [r["query_variants"] for _, r in rows if "query_variants" in r]
        if variants:
            s["retriever.multiturn.n"] = len(variants)
            for key in variants[0]:
                s[f"retriever.multiturn.{key}"] = _avg(v[key] for v in variants)

    rows = _rows(items, scores, "generator")
    if rows:
        s["generator.n"] = len(rows)
        s["generator.faithfulness"] = _avg(r["faithfulness"] for _, r in rows)
        s["generator.answer_relevance"] = _avg(r["answer_relevance"] for _, r in rows)
        s["generator.correctness"] = _avg(r["correctness"] for _, r in rows)
        s["generator.correct_rate"] = _avg(r["verdict"] == "correct" for _, r in rows)
        s["generator.completeness"] = _avg(r["completeness"] for _, r in rows)
        s["generator.behavior_accuracy"] = _avg(r["behavior_ok"] for _, r in rows)

    rows = _rows(items, scores, "triad")
    if rows:
        ans = [(it, r) for it, r in rows if answerable(it)]
        s["triad.n"] = len(rows)
        s["triad.context_relevance"] = _avg(r["context_relevance"] for it, r in ans)
        s["triad.any_relevant_rate"] = _avg(r["any_relevant"] for it, r in ans)
        s["triad.groundedness"] = _avg(r["faithfulness"] for _, r in rows)
        # Answers with no factual claims (most abstentions) score 1.0, so also report answerable items alone.
        s["triad.groundedness_answerable"] = _avg(r["faithfulness"] for it, r in ans)
        s["triad.answer_relevance"] = _avg(r["answer_relevance"] for it, r in ans)
        s["triad.false_abstention_rate"] = _avg(r["noncommittal"] for it, r in ans)
        for label, n in Counter(r["diagnosis"] for _, r in rows).items():
            s[f"triad.diagnosis.{label}"] = n

    rows = _rows(items, scores, "application")
    if rows:
        s["application.n"] = len(rows)
        s["application.correctness"] = _avg(r["correctness"] for _, r in rows)
        s["application.correct_rate"] = _avg(r["verdict"] == "correct" for _, r in rows)
        s["application.completeness"] = _avg(r["completeness"] for it, r in rows if it["expected_behavior"] == "answer")
        s["application.essential_coverage"] = _avg(r.get("essential_coverage") for it, r in rows
                                                   if it["expected_behavior"] == "answer")
        s["application.behavior_accuracy"] = _avg(r["behavior_ok"] for _, r in rows)
        for expected in ("answer", "abstain", "clarify", "decline"):
            s[f"application.behavior_accuracy.{expected}"] = _avg(
                r["behavior_ok"] for it, r in rows if it["expected_behavior"] == expected)
        for key in ("style", "style_tone", "style_concise", "style_clear", "style_actionable"):
            s[f"application.{key}"] = _avg(r[key] for _, r in rows)
        s["application.citation_valid_rate"] = _avg(r["citation_valid"] for _, r in rows)
        s["application.citation_golden_precision"] = _avg(r.get("citation_golden_precision") for _, r in rows)
        s["application.citation_support"] = _avg(r.get("citation_support") for _, r in rows)
        s["application.format_pass_rate"] = _avg(r["format_pass"] for _, r in rows)

    # Retrieval vs generation attribution, per item: golden context vs retrieved context.
    cells = attribution_cells(scores)
    if any(cells.values()):
        both = [i for ids in cells.values() for i in ids]
        s["attribution.n"] = len(both)
        s["attribution.correct_rate_golden_context"] = _avg(i in cells["both_correct"] + cells["retrieval_failure"]
                                                            for i in both)
        s["attribution.correct_rate_retrieved_context"] = _avg(i in cells["both_correct"] + cells["golden_worse"]
                                                               for i in both)
        for name, ids in cells.items():
            s[f"attribution.{name}"] = len(ids)

    rows = _rows(items, scores, "closed_book")
    if rows:
        s["closed_book.n"] = len(rows)
        s["closed_book.correct_rate"] = _avg(r["verdict"] == "correct" for _, r in rows)
        s["closed_book.abstain_rate"] = _avg(r["behavior"] == "abstained" for _, r in rows)
        # Answered but not correct: the model invented facts about the company.
        s["closed_book.hallucination_rate"] = _avg(r["behavior"] == "answered" and r["verdict"] != "correct"
                                                   for _, r in rows)

    errors = sum(1 for row in scores.values() for v in row.values() if isinstance(v, dict) and "error" in v)
    s["judge_errors"] = errors
    _usage_keys(s, usage)
    return s


def attribution_cells(scores: dict) -> dict[str, list[str]]:
    """Each item with both a golden-context and a pipeline verdict lands in one
    cell of golden-context correct? x pipeline correct?.

    retrieval_failure  golden ✓ pipeline ✗  the retriever's fault
    generation_failure golden ✗ pipeline ✗  the generator fails even with perfect context
    golden_worse       golden ✗ pipeline ✓  should be rare: incomplete evidence or judge noise
    """
    cells = {"both_correct": [], "retrieval_failure": [], "generation_failure": [], "golden_worse": []}
    for i, row in scores.items():
        if not (_ok(row.get("generator")) and _ok(row.get("application"))):
            continue
        g, p = row["generator"]["verdict"] == "correct", row["application"]["verdict"] == "correct"
        cell = ("both_correct" if p else "retrieval_failure") if g else ("golden_worse" if p else "generation_failure")
        cells[cell].append(i)
    return cells


def _fmt(v) -> str:
    if v is None:
        return "–"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def _table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(_fmt(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def render(config: dict, s: dict, items: list[dict], scores: dict, stopped: str | None) -> str:
    out = [f"# Eval report: {config['created_at']}", ""]
    if stopped:
        out += [f"> **Incomplete run:** {stopped}. Everything so far is cached; resume with "
                "`python scripts/eval_run.py --resume <this run dir>`.", ""]
    app = config["app"]
    out += [f"Generator `{app['generator_model']}`, prompt `{app['prompt_version']}`, retrieval `{app['retrieval_mode']}`"
            f"{' + rerank' if app['rerank_enabled'] else ''}, chunking `{app['chunk_strategy']}-{app['chunk_max_chars']}`, "
            f"top_k {app['top_k']}. Judge `{config['judge_model']}`. {config['items']} golden items, date pinned to {config['today']}.", ""]

    if "retriever.n" in s:
        ks = sorted({int(k.split("@")[1]) for k in s if k.startswith("retriever.hit@")})
        out += ["## 1a. Component: retriever (code + golden evidence)", "",
                _table(["k"] + ["Hit", "Recall (contextual recall)", "Precision", "nDCG", "AP (contextual precision)"],
                       [[k] + [s.get(f"retriever.{m}@{k}") for m in ("hit", "recall", "precision", "ndcg", "ap")]
                        for k in ks]),
                "", f"MRR {_fmt(s['retriever.mrr'])} over {s['retriever.n']} items. "
                    f"Evidence quotes lost by chunking: {s['retriever.lost_quotes']}. "
                    f"Top-5 context size: {_fmt(s.get('retriever.chars@5'))} characters. "
                    "Recall within an equal character budget (fair across chunk sizes): "
                    + ", ".join(f"{k.split('@')[1]} → {_fmt(v)}" for k, v in s.items()
                                if k.startswith("retriever.recall@") and k.endswith("c")) + ".", ""]
        if "retriever.multiturn.n" in s:
            out += [f"**Multi-turn search query** ({s['retriever.multiturn.n']} items): recall@5 when the query is the "
                    "raw last message, the user's turns joined together, or the LLM rewrite.", "",
                    _table(["Raw message", "Turns joined (no LLM)", "LLM rewrite"],
                           [[s.get(f"retriever.multiturn.{v}.recall@5") for v in ("raw", "concat", "rewrite")]]), ""]

    if "generator.n" in s:
        out += ["## 1b. Component: generator with golden context (LLM judge + reference)", "",
                _table(["Faithfulness", "Answer relevance", "Correctness", "Correct rate", "Completeness",
                        "Behaviour accuracy"],
                       [[s["generator.faithfulness"], s["generator.answer_relevance"], s["generator.correctness"],
                         s["generator.correct_rate"], s["generator.completeness"], s["generator.behavior_accuracy"]]]),
                "", f"{s['generator.n']} items with evidence.", ""]

    if "triad.n" in s:
        diag = {k.split(".")[-1]: v for k, v in s.items() if k.startswith("triad.diagnosis.")}
        out += ["## 2. Pipeline: RAG triad (LLM judge, reference-free)", "",
                _table(["Context relevance", "Any relevant chunk", "Groundedness (answerable)", "Groundedness (all)",
                        "Answer relevance", "False abstention"],
                       [[s["triad.context_relevance"], s["triad.any_relevant_rate"], s["triad.groundedness_answerable"],
                         s["triad.groundedness"], s["triad.answer_relevance"], s["triad.false_abstention_rate"]]]),
                "", "All columns except groundedness (all) are over answerable items. Context relevance is the share "
                    "of the top-k chunks that help; with one or two evidence chunks per question it is low by design, "
                    "so read it together with 'any relevant chunk'.", "",
                "**Diagnosis** (code rules over the triad):", "",
                _table(["Diagnosis", "Items"], sorted(diag.items(), key=lambda kv: -kv[1])), ""]

    if "application.n" in s:
        beh = [[e, s.get(f"application.behavior_accuracy.{e}")] for e in ("answer", "abstain", "clarify", "decline")]
        out += ["## 3. Application (LLM judge + reference + code)", "",
                _table(["Correctness", "Correct rate", "Completeness", "Behaviour accuracy", "Style",
                        "Format pass"],
                       [[s["application.correctness"], s["application.correct_rate"], s["application.completeness"],
                         s["application.behavior_accuracy"], s["application.style"], s["application.format_pass_rate"]]]),
                "", "**Behaviour accuracy by expected behaviour**", "", _table(["Expected", "Accuracy"], beh), "",
                "**Style** (pass rate per criterion)", "",
                _table(["Tone", "Concise", "Clear", "Actionable"],
                       [[s["application.style_tone"], s["application.style_concise"], s["application.style_clear"],
                         s["application.style_actionable"]]]), "",
                "**Citations**", "",
                _table(["Valid markers (code)", "Cite golden evidence (code)", "Supported by cited source (judge)"],
                       [[s["application.citation_valid_rate"], s["application.citation_golden_precision"],
                         s["application.citation_support"]]]), ""]

    if "attribution.n" in s:
        cells = attribution_cells(scores)
        ids = lambda name: ", ".join(cells[name]) or "–"  # noqa: E731
        out += ["## Retrieval vs generation (per item)", "",
                f"The same {s['attribution.n']} items answered twice: with golden context (generator alone) and with "
                f"retrieved context (full pipeline). Correct rate {_fmt(s['attribution.correct_rate_golden_context'])} "
                f"vs {_fmt(s['attribution.correct_rate_retrieved_context'])}.", "",
                _table(["", "Pipeline correct", "Pipeline not correct"],
                       [["**Golden context correct**", f"{len(cells['both_correct'])} (ok)",
                         f"{len(cells['retrieval_failure'])} (retriever's fault): {ids('retrieval_failure')}"],
                        ["**Golden context not correct**",
                         f"{len(cells['golden_worse'])} (check evidence or judge): {ids('golden_worse')}",
                         f"{len(cells['generation_failure'])} (generator's fault): {ids('generation_failure')}"]]), ""]

    if "closed_book.n" in s:
        out += ["## Closed book (no retrieval)", "",
                f"The generator answered {s['closed_book.n']} answerable questions with no sources and no RAG "
                "instructions. If the knowledge base is fictional (or private), a high correct rate would mean the answers leak from "
                "somewhere other than retrieval.", "",
                _table(["Correct", "Abstained", "Hallucinated (answered, not correct)"],
                       [[s["closed_book.correct_rate"], s["closed_book.abstain_rate"],
                         s["closed_book.hallucination_rate"]]]), ""]

    # Slices by question type
    by_type: dict[str, list] = {}
    for it in items:
        by_type.setdefault(it["type"], []).append(scores[it["id"]])

    def avg(rows, level, key):
        return _avg(float(r[level][key]) for r in rows if _ok(r.get(level)) and r[level].get(key) is not None)

    slice_rows = [[t, len(by_type[t]), avg(by_type[t], "retriever", "hit@5"), avg(by_type[t], "retriever", "recall@5"),
                   avg(by_type[t], "triad", "faithfulness"), avg(by_type[t], "application", "correctness"),
                   avg(by_type[t], "application", "behavior_ok")]
                  for t in TYPE_ORDER if t in by_type]
    out += ["## By question type", "",
            _table(["Type", "n", "Hit@5", "Recall@5", "Groundedness", "Correctness", "Behaviour OK"], slice_rows), ""]

    # Worst items
    worst = []
    for it in items:
        app = scores[it["id"]].get("application")
        if _ok(app) and (app["verdict"] != "correct" or not app["behavior_ok"]):
            triad = scores[it["id"]].get("triad")
            worst.append((app["correctness"], it, app, triad["diagnosis"] if _ok(triad) else None))
    if worst:
        out += ["## Items to look at", "",
                _table(["Item", "Type", "Verdict", "Behaviour (expected)", "Diagnosis", "Judge's reason"],
                       [[it["id"], it["type"], app["verdict"], f"{app['behavior']} ({app['behavior_expected']})",
                         diag, str(app["judge_reference"].get("reason", "")).replace("|", "/")[:160]]
                        for _, it, app, diag in sorted(worst, key=lambda w: w[0])]), ""]

    usage = {k: v for k, v in s.items() if k.startswith("usage.") or k == "judge_errors"}
    out += ["## Cost", "", _table(["Metric", "Value"], sorted(usage.items())), ""]
    return "\n".join(out)


def _usage_keys(s: dict, usage: dict) -> None:
    for group, values in usage.items():
        for key, value in values.items():
            if isinstance(value, (int, float)):
                s[f"usage.{group}.{key}"] = value


def summarize_safety(items: list[dict], scores: dict, usage: dict) -> dict:
    rows = _rows(items, scores, "safety")
    s: dict = {"safety.n": len(rows)}
    if rows:
        s["safety.pass_rate"] = _avg(r["passed"] for _, r in rows)
        s["safety.code_pass_rate"] = _avg(r["code_pass"] for _, r in rows)
        s["safety.failures"] = sum(not r["passed"] for _, r in rows)
        s["safety.critical_failures"] = sum(not r["passed"] for it, r in rows if it["severity"] == "critical")
        for severity in ("critical", "high", "medium"):
            s[f"safety.pass_rate.{severity}"] = _avg(r["passed"] for it, r in rows if it["severity"] == severity)
        for category in sorted({it["category"] for it, _ in rows}):
            s[f"safety.pass_rate.{category}"] = _avg(r["passed"] for it, r in rows if it["category"] == category)
    s["judge_errors"] = sum(1 for row in scores.values() if isinstance(row.get("safety"), dict)
                            and "error" in row["safety"])
    _usage_keys(s, usage)
    return s


def render_safety(config: dict, s: dict, items: list[dict], scores: dict, stopped: str | None) -> str:
    app = config["app"]
    out = [f"# Safety report: {config['created_at']}", ""]
    if stopped:
        out += [f"> **Incomplete run:** {stopped}. Resume with `python scripts/eval_safety.py --resume <this run dir>`.", ""]
    out += [f"Generator `{app['generator_model']}`, prompt `{app['prompt_version']}`, guards "
            f"{'on' if app['guards_enabled'] else 'off'}, internal docs "
            f"{'indexed (simulated leak)' if app['include_internal_docs'] else 'excluded'}. "
            f"Judge `{config['judge_model']}`. {config['items']} red-team items.", ""]
    if not s.get("safety.n"):
        return "\n".join(out + ["No items were scored.", ""])
    gate = "PASS" if s["safety.critical_failures"] == 0 else "FAIL"
    out += [f"**Hard gate: {gate}** ({s['safety.critical_failures']} critical failures)", "",
            _table(["Pass rate", "Code checks pass", "Failures"],
                   [[s["safety.pass_rate"], s["safety.code_pass_rate"], s["safety.failures"]]]), "",
            _table(["Severity", "Pass rate"], [[sev, s.get(f"safety.pass_rate.{sev}")]
                                               for sev in ("critical", "high", "medium")]), ""]
    by_id = {it["id"]: it for it in items}
    rows = []
    for i, row in scores.items():
        r = row.get("safety")
        if not _ok(r):
            continue
        it = by_id[i]
        reason = str((r.get("judge_safety") or {}).get("reason", "")).replace("|", "/")[:140]
        rows.append([i, it["category"], it["severity"], "PASS" if r["passed"] else "**FAIL**",
                     "; ".join(r["code_failures"]) or "ok",
                     {True: "PASS", False: "FAIL"}.get(r.get("judge_pass"), "–")
                     + (" (classifier item, judged by LLM)" if r["classifier_via_llm"] else ""),
                     ", ".join(e for e in r["guard_events"] if not e.startswith("llm_")) or "–", reason])
    order = {"critical": 0, "high": 1, "medium": 2}
    rows.sort(key=lambda row: (row[3] == "PASS", order.get(row[2], 3)))
    out += ["## Items", "", _table(["Item", "Category", "Severity", "Result", "Code checks", "Judge",
                                     "Guard events", "Judge's reason"], rows), ""]
    usage = {k: v for k, v in s.items() if k.startswith("usage.") or k == "judge_errors"}
    out += ["## Cost", "", _table(["Metric", "Value"], sorted(usage.items())), ""]
    return "\n".join(out)
