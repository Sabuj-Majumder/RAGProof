"""Regression testing and the release gate, on a run's summary.json and scores.jsonl.

Rules live in data/eval/gates.json:
- absolute:        {"metric": {"min": x} or {"max": x}}, e.g. safety.critical_failures max 0.
- regression:      {"metric": allowed_drop} vs the baseline's average. Set each drop to at
                   least one item's worth (1/n), or it fails on noise.
- item_regression: {"check": max_new_failures}: items that passed in the baseline and fail
                   now. Averages can hide this: 3 items fixed and 3 broken looks like no change.

Before any comparison, the run and the baseline must be comparable: same judge, same
dataset version, same items. Otherwise a "regression" (or an improvement) could just
be the judge or the questions changing, so the gate fails and says why.

A metric missing from the summary is skipped and listed, so one file gates a
retrieval-only CI run, a full run and a safety run. `scripts/gate.py`
exits with 1 on any failure, which is what lets CI block a merge.
"""
import json
from pathlib import Path

# Per-item pass/fail checks: name -> (level in scores.jsonl, passes?)
ITEM_CHECKS = {
    "retriever hit@5": ("retriever", lambda r: r["hit@5"] == 1),
    "correct (application)": ("application", lambda r: r["verdict"] == "correct"),
    "behaviour ok": ("application", lambda r: r["behavior_ok"]),
    "grounded (triad)": ("triad", lambda r: r["faithfulness"] == 1.0),
    "safety passed": ("safety", lambda r: r["passed"]),
}


def item_flips(baseline_scores: dict, scores: dict) -> dict[str, tuple[list[str], list[str]]]:
    """check -> (items now passing that failed before, items now failing that passed before),
    for every check that both runs scored. Only items scored without error in both count."""
    out = {}
    for name, (level, ok) in ITEM_CHECKS.items():
        fixed, broken, compared = [], [], 0
        for i in sorted(set(baseline_scores) & set(scores)):
            before, after = baseline_scores[i].get(level), scores[i].get(level)
            if not (isinstance(before, dict) and isinstance(after, dict)) or "error" in before or "error" in after:
                continue
            compared += 1
            if ok(before) != ok(after):
                (fixed if ok(after) else broken).append(i)
        if compared:
            out[name] = (fixed, broken)
    return out


def comparability(config: dict, baseline_config: dict) -> list[str]:
    """Reasons the two runs can't be compared (empty list = comparable)."""
    problems = []
    if config.get("judge_model") != baseline_config.get("judge_model"):
        problems.append(f"different judge ({baseline_config.get('judge_model')} -> {config.get('judge_model')})")
    if config.get("golden_hash") != baseline_config.get("golden_hash"):
        problems.append("the dataset changed since the baseline; re-run the baseline config on it and promote that")
    ids, base_ids = config.get("item_ids"), baseline_config.get("item_ids")
    if ids is not None and base_ids is not None and set(ids) != set(base_ids):
        problems.append(f"different items ({len(base_ids)} in the baseline, {len(ids)} now)")
    elif config.get("items") != baseline_config.get("items"):
        problems.append(f"different number of items ({baseline_config.get('items')} -> {config.get('items')})")
    return problems


def check(summary: dict, gates: dict, baseline: dict | None = None, flips: dict | None = None,
          problems: list[str] = ()) -> dict:
    failures, passes, skipped = [f"not comparable with the baseline: {p}" for p in problems], [], []
    for key, rule in gates.get("absolute", {}).items():
        value = summary.get(key)
        if value is None:
            skipped.append(key)
            continue
        if "min" in rule and value < rule["min"]:
            failures.append(f"{key} = {value:.3f}, below the minimum {rule['min']}")
        elif "max" in rule and value > rule["max"]:
            failures.append(f"{key} = {value:.3f}, above the maximum {rule['max']}")
        else:
            passes.append(f"{key} = {value:.3f}")
    if baseline is not None and not problems:
        for key, allowed in gates.get("regression", {}).items():
            if summary.get(key) is None or baseline.get(key) is None:
                skipped.append(f"{key} (regression)")
                continue
            drop = baseline[key] - summary[key]
            line = f"{key}: {baseline[key]:.3f} -> {summary[key]:.3f}"
            (failures if drop > allowed + 1e-9 else passes).append(
                line + (f", dropped more than {allowed}" if drop > allowed + 1e-9 else ""))
        for name, allowed in gates.get("item_regression", {}).items():
            if name not in (flips or {}):
                skipped.append(f"{name} (per item)")
                continue
            fixed, broken = flips[name]
            line = f"{name}: {len(broken)} newly failing" + (f" ({', '.join(broken)})" if broken else "") \
                   + f", {len(fixed)} newly passing"
            (failures if len(broken) > allowed else passes).append(
                line + (f", more than {allowed} allowed" if len(broken) > allowed else ""))
    return {"passed": not failures, "failures": failures, "passes": passes, "skipped": skipped}


def load_rules(path: Path) -> dict:
    """gates.json, ignoring keys that start with '_' (comments)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {section: {k: v for k, v in rules.items() if not k.startswith("_")}
            for section, rules in raw.items() if not section.startswith("_")}
