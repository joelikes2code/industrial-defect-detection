"""How often does the label-free CutPaste selector pick the score method that turns out best on the test set?
Computed from the metrics.json files a benchmark run already saved. No retraining, no GPU, no dataset.

Usage:
    python -m defect_detection.selection
    python -m defect_detection.selection --runs results/128px results/256px --extra-runs results/epochs200/128px

Writes results/cutpaste_selection.{json,md}.

For every seed the run recorded which of the four score methods (scoring.SCORE_METHODS) the selector chose from
good validation images vs. their CutPaste twins (evaluate.synthetic_selection), and the real test image AUROC of
all four methods. From those, per seed:
  hit     the chosen method is the test-best one (or tied for best)
  regret  test AUROC of the test-best method minus that of the chosen one (0 on a hit)
  spread  test AUROC of the best minus the worst method: how much the choice could matter at all
  tie     the top synthetic AUROCs were exactly tied, so the selector's tie-break decided, not the data.
          evaluate.synthetic_selection breaks ties towards the configured default, and otherwise towards the
          first method in SCORE_METHODS order (raw_topk).
Baselines: always picking one fixed method, and picking at random (expected hit rate = share of methods tied for
best; expected regret = mean regret over the four methods).

The 5 seeds of a category share one test set, so they are not independent trials: read per-category counts, not
a p-value on the pooled hit rate.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from defect_detection.benchmark import CATEGORIES, OBJECTS, TEXTURES

MATTERS = 0.01  # spread (best minus worst test AUROC) at or above which the choice is counted as mattering
SHORT = {"raw_topk": "raw-topk", "raw_smoothmax": "raw-smax", "std_topk": "std-topk", "std_smoothmax": "std-smax"}


def _methods(per_seed: dict) -> list[str]:
    """The score methods a run evaluated, read from its own keys (so older or newer runs need no code change)."""
    first = next(iter(per_seed.values()))
    return [k.removeprefix("synthetic_val_auroc_") for k in first if k.startswith("synthetic_val_auroc_")]


def seed_records(metrics: dict) -> list[dict]:
    """One record per seed: the selector's choice, the test-best method(s), regret, spread and tie flag."""
    methods = _methods(metrics["per_seed"])
    default = metrics["config"]["score_method"]
    out = []
    for seed, m in metrics["per_seed"].items():
        test = {k: m[f"image_auroc_{k}"] for k in methods}
        synth = {k: m[f"synthetic_val_auroc_{k}"] for k in methods}
        chosen = metrics["training"][seed]["selected_method"]
        best = max(test.values())
        top_synth = sorted(synth.values(), reverse=True)
        out.append({
            "seed": int(seed), "selected": chosen,
            "test_best": [k for k in methods if test[k] == best],
            "hit": test[chosen] == best,
            "regret": best - test[chosen],
            "regret_default": best - test[default],
            "regret_random": float(np.mean([best - v for v in test.values()])),
            "chance_hit": sum(v == best for v in test.values()) / len(methods),
            "spread": best - min(test.values()),
            "tie": len(top_synth) > 1 and top_synth[0] == top_synth[1],
            "fixed_hit": {k: test[k] == best for k in methods},
        })
    return out


def summarize(records: list[dict]) -> dict:
    n = len(records)
    matters = [r for r in records if r["spread"] >= MATTERS]
    methods = list(records[0]["fixed_hit"])
    return {
        "seeds": n,
        "hits": sum(r["hit"] for r in records),
        "hit_rate": float(np.mean([r["hit"] for r in records])),
        "chance_hit_rate": float(np.mean([r["chance_hit"] for r in records])),
        "fixed_hit_rate": {k: float(np.mean([r["fixed_hit"][k] for r in records])) for k in methods},
        "seeds_where_choice_matters": len(matters),
        "hits_where_choice_matters": sum(r["hit"] for r in matters),
        "mean_regret": float(np.mean([r["regret"] for r in records])),
        "mean_regret_default": float(np.mean([r["regret_default"] for r in records])),
        "mean_regret_random": float(np.mean([r["regret_random"] for r in records])),
        "max_regret": float(max(r["regret"] for r in records)),
        "mean_spread": float(np.mean([r["spread"] for r in records])),
        "tie_decided": sum(r["tie"] for r in records),
        "picks": dict(Counter(r["selected"] for r in records).most_common()),
        "test_best": dict(Counter(k for r in records for k in r["test_best"]).most_common()),
    }


def analyze_run(run_dir: Path, categories: list[str] = CATEGORIES) -> dict | None:
    """Per-category and pooled selector statistics for one benchmark run directory, or None if it has none
    (e.g. a PatchCore run, which has no score methods to choose between)."""
    cats, pooled, default = {}, [], None
    for cat in categories:
        f = run_dir / cat / "metrics.json"
        if not f.exists():
            continue
        metrics = json.loads(f.read_text())
        if metrics.get("method", "reconstruction") != "reconstruction":
            continue
        records = seed_records(metrics)
        default = metrics["config"]["score_method"]
        cats[cat] = {"summary": summarize(records), "per_seed": records,
                     "img_size": metrics["config"]["img_size"], "epochs": metrics["config"]["epochs"]}
        pooled += records
    if not cats:
        return None
    sizes = {c["img_size"] for c in cats.values()}
    epochs = {c["epochs"] for c in cats.values()}
    return {"run": run_dir.as_posix(), "default_method": default, "img_size": sorted(sizes),
            "epochs": sorted(epochs), "categories": cats, "pooled": summarize(pooled)}


def _counts(c: dict) -> str:
    return ", ".join(f"{SHORT.get(k, k)} {v}" for k, v in c.items())


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def category_table(result: dict) -> list[str]:
    head = (f"`{result['run']}` ({'/'.join(map(str, result['img_size']))} px, "
            f"{'/'.join(map(str, result['epochs']))} epochs, fixed default `{result['default_method']}`):")
    lines = [head, "",
             "| Category | Selector picked | Best on test | Hits | Tie-decided | Spread (best − worst) | "
             "Regret, selector | Regret, fixed default |",
             "|---|---|---|---|---|---|---|---|"]

    def row(name, s):
        return (f"| {name} | {_counts(s['picks'])} | {_counts(s['test_best'])} | {s['hits']}/{s['seeds']} | "
                f"{s['tie_decided']}/{s['seeds']} | {s['mean_spread']:.3f} | {s['mean_regret']:.3f} | "
                f"{s['mean_regret_default']:.3f} |")

    cats = result["categories"]
    for group, members in (("Textures", TEXTURES), ("Objects", OBJECTS)):
        present = [c for c in members if c in cats]
        if present:
            lines.append(f"| *{group}* |" + " |" * 7)
            lines += [row(c, cats[c]["summary"]) for c in present]
            lines.append(row(f"*All {group.lower()}*",
                             summarize([x for c in present for x in cats[c]["per_seed"]])))
    lines.append(row("**All**", result["pooled"]))
    return lines


def summary_table(results: list[dict]) -> list[str]:
    lines = ["| Run | Categories | Seeds | Selector hit rate | Chance | Best fixed method | "
             f"Hits where choice matters (spread ≥ {MATTERS}) | Mean regret: selector / fixed default / random | "
             "Tie-decided picks |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        p = r["pooled"]
        best_fixed = max(p["fixed_hit_rate"], key=p["fixed_hit_rate"].get)
        lines.append(
            f"| `{r['run']}` | {len(r['categories'])} | {p['seeds']} | **{_pct(p['hit_rate'])}** ({p['hits']}) | "
            f"{_pct(p['chance_hit_rate'])} | {SHORT.get(best_fixed, best_fixed)} "
            f"{_pct(p['fixed_hit_rate'][best_fixed])} | {p['hits_where_choice_matters']}/"
            f"{p['seeds_where_choice_matters']} | {p['mean_regret']:.4f} / {p['mean_regret_default']:.4f} / "
            f"{p['mean_regret_random']:.4f} | {p['tie_decided']}/{p['seeds']} |")
    return lines


def markdown(detailed: list[dict], extra: list[dict]) -> str:
    lines = ["Label-free CutPaste score selection vs. the test set. Each seed's selector chose one of the four score "
             "methods from good validation images and their CutPaste twins; \"best on test\" is the method with the "
             "highest real test image AUROC for that seed (ties count for all tied methods). Regret = test AUROC "
             "lost against the test-best method. Made by `python -m defect_detection.selection` from the saved "
             "metrics.json files.", "", "**Summary**", ""]
    lines += summary_table(detailed + extra)
    lines += ["", "Chance = expected hit rate of a random pick. Best fixed method = the single method that, always "
              "chosen, would hit most often (it is chosen with hindsight, so it is an upper reference, not a "
              "label-free alternative). Tie-decided = the top synthetic AUROCs were exactly equal, so the selector's "
              "tie-break, not the data, made the pick. Seeds of one category share a test set, so the pooled hit "
              "rate is not from independent trials."]
    for r in detailed:
        lines += ["", f"**Per category, `{r['run']}`**", ""] + category_table(r)
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", default=["results/128px", "results/256px"],
                   help="run directories with a per-category table and a summary row")
    p.add_argument("--extra-runs", nargs="*",
                   default=["results/archive_100ep_percentile/128px", "results/archive_100ep_percentile/256px",
                            "results/holdout_split/128px", "results/holdout_split/256px",
                            "results/epochs200/128px", "results/epochs200/256px"],
                   help="run directories with a summary row only (skipped if missing)")
    p.add_argument("--out", default="results/cutpaste_selection")
    a = p.parse_args()
    detailed = [r for r in (analyze_run(Path(d)) for d in a.runs) if r]
    if not detailed:
        raise SystemExit(f"no reconstruction metrics.json found under {a.runs}")
    extra = [r for r in (analyze_run(Path(d)) for d in a.extra_runs) if r]
    out = Path(a.out)
    out.with_suffix(".json").write_text(json.dumps({"matters_threshold": MATTERS, "runs": detailed + extra},
                                                   indent=2))
    text = markdown(detailed, extra)
    out.with_suffix(".md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
