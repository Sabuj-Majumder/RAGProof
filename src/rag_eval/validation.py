"""Judge validation: can we trust the LLM judge's correctness verdicts?

1. `sample_for_labeling` picks N application-level judgments from a run,
   stratified by the judge's verdict, and writes them to a CSV *without* the
   judge's verdict, so your label isn't anchored on it.
2. You fill in `human_verdict` (correct / partial / incorrect) by hand.
3. `agreement` compares your labels with the judge's: raw agreement and
   Cohen's kappa, on the 3-level verdict and on pass/fail (correct vs not).

`consistency` re-asks the judge the same question with the cache off, to
measure how often it changes its own mind. The cache otherwise hides this.
"""
import csv
import json
import random
from collections import Counter
from pathlib import Path

from rag_eval.judge import Judge, JudgeError
from rag_eval.metrics.application import reference
from rag_eval.report import _fmt, _table

VERDICTS = ("correct", "partial", "incorrect")
LABELS_FILE = "judge_labels.csv"
FIELDS = ["id", "type", "expected_behavior", "history", "question", "reference_answer", "answer",
          "human_verdict", "notes"]


def load_run(run_dir: Path) -> tuple[dict, dict]:
    """(scores by id, pipeline predictions by id) of a finished run."""
    def jsonl(name):
        path = Path(run_dir) / name
        return {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r} \
            if path.exists() else {}
    return jsonl("scores.jsonl"), jsonl("predictions.jsonl")


def _judged(scores: dict) -> dict[str, str]:
    """id -> the judge's application-level verdict, for items it scored."""
    return {i: row["application"]["verdict"] for i, row in scores.items()
            if isinstance(row.get("application"), dict) and row["application"].get("verdict") in VERDICTS}


def stratified_sample(by_label: dict[str, str], n: int, seed: int = 0) -> list[str]:
    """Round-robin over labels so rare verdicts (usually the failures) are represented."""
    rng = random.Random(seed)
    pools = {}
    for i, lab in sorted(by_label.items()):
        pools.setdefault(lab, []).append(i)
    for pool in pools.values():
        rng.shuffle(pool)
    picked = []
    while len(picked) < n and any(pools.values()):
        for lab in sorted(pools):
            if pools[lab] and len(picked) < n:
                picked.append(pools[lab].pop())
    rng.shuffle(picked)  # so the CSV order doesn't give the judge's verdict away
    return picked


def sample_for_labeling(run_dir: Path, items: list[dict], n: int = 30, seed: int = 0) -> Path:
    scores, preds = load_run(run_dir)
    by_id = {it["id"]: it for it in items}
    path = Path(run_dir) / LABELS_FILE
    if path.exists():
        raise FileExistsError(f"{path} already exists; delete it to draw a new sample")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for i in stratified_sample(_judged(scores), n, seed):
            it = by_id[i]
            writer.writerow({"id": i, "type": it["type"], "expected_behavior": it["expected_behavior"],
                             "history": " / ".join(f"{m['role']}: {m['content']}" for m in it["conversation_history"]),
                             "question": it["question"], "reference_answer": it["reference_answer"],
                             "answer": preds[i]["answer"], "human_verdict": "", "notes": ""})
    return path


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    """Agreement beyond chance: 1 perfect, 0 no better than chance. None if undefined."""
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[lab] * cb[lab] for lab in set(a) | set(b)) / (n * n)
    return None if pe == 1 else round((po - pe) / (1 - pe), 4)


def agreement(run_dir: Path) -> tuple[dict, str]:
    scores, _ = load_run(run_dir)
    judged = _judged(scores)
    with open(Path(run_dir) / LABELS_FILE, newline="", encoding="utf-8") as f:
        labels = {r["id"]: r["human_verdict"].strip().lower() for r in csv.DictReader(f)}
    bad = sorted(i for i, v in labels.items() if v and v not in VERDICTS)
    if bad:
        raise ValueError(f"human_verdict must be one of {VERDICTS}; check {bad}")
    ids = [i for i, v in labels.items() if v and i in judged]
    human, judge = [labels[i] for i in ids], [judged[i] for i in ids]
    hp, jp = [v == "correct" for v in human], [v == "correct" for v in judge]
    res = {"n": len(ids), "unlabelled": sum(1 for v in labels.values() if not v),
           "agreement": round(sum(h == j for h, j in zip(human, judge)) / len(ids), 4) if ids else None,
           "kappa": cohen_kappa(human, judge),
           "pass_fail_agreement": round(sum(h == j for h, j in zip(hp, jp)) / len(ids), 4) if ids else None,
           "pass_fail_kappa": cohen_kappa([str(v) for v in hp], [str(v) for v in jp]),
           "confusion": {h: {j: sum(1 for x, y in zip(human, judge) if (x, y) == (h, j)) for j in VERDICTS}
                         for h in VERDICTS},
           "disagreements": [{"id": i, "human": labels[i], "judge": judged[i],
                              "judge_reason": scores[i]["application"]["judge_reference"].get("reason", "")}
                             for i in ids if labels[i] != judged[i]]}
    return res, _agreement_markdown(res)


def _agreement_markdown(res: dict) -> str:
    out = ["# Judge agreement (correctness verdict)", "",
           f"{res['n']} labelled items ({res['unlabelled']} still unlabelled).", "",
           _table(["", "Agreement", "Cohen's kappa"],
                  [["3-level (correct / partial / incorrect)", res["agreement"], res["kappa"]],
                   ["Pass / fail (correct vs not)", res["pass_fail_agreement"], res["pass_fail_kappa"]]]), "",
           "Rough guide for kappa: below 0.4 don't trust the metric, 0.4-0.6 moderate, 0.6-0.8 substantial, "
           "above 0.8 near-perfect. With 30 items the uncertainty is large (about ±0.15), so look at the "
           "disagreements, not just the number.", "",
           "**Confusion** (rows: you, columns: judge)", "",
           _table(["You \\ judge", *VERDICTS], [[h, *(res["confusion"][h][j] for j in VERDICTS)] for h in VERDICTS]),
           ""]
    if res["disagreements"]:
        out += ["**Disagreements**", "",
                _table(["Item", "You", "Judge", "Judge's reason"],
                       [[d["id"], d["human"], d["judge"], str(d["judge_reason"]).replace("|", "/")[:200]]
                        for d in res["disagreements"]]), ""]
    return "\n".join(out)


def consistency(judge: Judge, run_dir: Path, items: list[dict], n: int = 10, repeats: int = 3,
                seed: int = 0) -> tuple[dict, str]:
    """Re-judge n answers `repeats` times with no cache; an item is stable if
    every verdict (including the original run's) is the same."""
    if judge.cache is not None:
        raise ValueError("consistency needs a judge with the cache off")
    scores, preds = load_run(run_dir)
    judged = _judged(scores)
    by_id = {it["id"]: it for it in items}
    rows = []
    for i in stratified_sample(judged, n, seed):
        verdicts = [judged[i]]
        for _ in range(repeats):
            try:
                verdicts.append(reference(judge, by_id[i], preds[i]["answer"])["verdict"])
            except JudgeError:
                verdicts.append("error")
        rows.append({"id": i, "verdicts": verdicts, "stable": len(set(verdicts)) == 1})
    res = {"n": len(rows), "repeats": repeats,
           "stable_rate": round(sum(r["stable"] for r in rows) / len(rows), 4) if rows else None, "items": rows}
    md = "\n".join(["# Judge consistency", "",
                    f"{res['n']} answers, judged {repeats} more times each with the cache off "
                    f"(first verdict = the original run). Stable: {_fmt(res['stable_rate'])}.", "",
                    _table(["Item", "Verdicts", "Stable"],
                           [[r["id"], " → ".join(r["verdicts"]), r["stable"]] for r in rows]), "",
                    "An unstable item means a one-item difference between two runs can be judge noise, "
                    "not a real change.", ""])
    return res, md
