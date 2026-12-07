"""Do good test images score like the good calibration images the threshold is set on? Validation/test score shift
and what it does to the conformal threshold. Computed from the metrics.json files a benchmark run already saved
(`calibration_scores` and `test_images`). No retraining, no GPU, no dataset.

Usage:
    python -m defect_detection.shift
    python -m defect_detection.shift --runs results/128px results/patchcore_256px --figure ""

Writes results/score_shift.{json,md} and results/score_shift.png.

The conformal threshold (evaluate.calibrated_threshold) promises a false-positive rate (FPR) of at most 5% on good
test images IF they are exchangeable with the good calibration images (held out from the training folder). Per run,
category and seed this compares the two sets of scores:

  shift AUC    P(good test score > calibration score), the Mann-Whitney statistic. 0.5 = no shift in the bulk of
               the distribution; 1.0 = every good test image scores above every calibration image.
  shift p      one-sided Mann-Whitney p-value (good test scores higher). Median over seeds is reported.
  FPR          share of good test images above the conformal threshold (the benchmark's own number).
  FPR p        exact permutation p-value of that FPR under exchangeability: the calibration and good test scores
               are pooled, re-split at random into sets of the original sizes many times, and the threshold and
               FPR recomputed. It asks whether the FPR is too high for the sample sizes, which is a question about
               the tail, while shift AUC is about the bulk. Median over seeds is reported.
  expected FPR what exchangeability predicts for this many calibration images: (n + 1 - k) / (n + 1), k the rank
               the conformal rule uses (just under 5% for n >= 19, 1/(n+1) below that).
  flagged      good test images above the threshold in at least 4 of the 5 seeds, listed by file name
               (test/good/NNN.png; data.MVTecDataset orders samples by folder, then file name). A few such images
               with no bulk shift point to specific outlying images rather than a shifted distribution.
  recalibrated mean FPR (and recall) on held-out good test images when half of the good test images, chosen at
               random, are added to the calibration set: what a deployment would get by calibrating on images from
               the production line. Recall is on all defective test images. This uses test images, so it is a
               diagnostic, not a benchmark number.

Seeds of a category share one test set (their calibration sets differ), so per-seed p-values are not independent:
read them per cell, not pooled. The reconstruction runs used the calibration images for early stopping too
(holdout="shared"), which could make them score slightly low; PatchCore has no early stopping, so a shift that shows
up in both methods is in the images, not in the model selection.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

from defect_detection.benchmark import CATEGORIES
from defect_detection.config import Config
from defect_detection.evaluate import calibrated_threshold

RUNS = ["results/128px", "results/256px", "results/patchcore_128px", "results/patchcore_256px"]
LABELS = {"128px": "Reconstruction 128", "256px": "Reconstruction 256",
          "patchcore_128px": "PatchCore 128", "patchcore_256px": "PatchCore 256"}
TARGET = 0.05
SHIFT_AUC = 0.6   # shift AUC at or above which (with median shift p < 0.05) a cell counts as shifted
N_PERM = 2000
N_RECAL = 200
FLAG_SEEDS = 4


def shift_auc(good: np.ndarray, cal: np.ndarray) -> float:
    """P(good test score > calibration score), ties counted half."""
    return float(mannwhitneyu(good, cal).statistic / (len(good) * len(cal)))


def fpr_at(cal: np.ndarray, good: np.ndarray, cfg: Config) -> float:
    return float((good > calibrated_threshold(cal, cfg, "conformal")).mean())


def permutation_p(cal: np.ndarray, good: np.ndarray, cfg: Config, rng: np.random.Generator,
                  n_perm: int = N_PERM) -> float:
    """P(FPR >= observed) when calibration and good test scores are exchangeable (random re-splits of the pool)."""
    observed = fpr_at(cal, good, cfg)
    pool, n = np.r_[cal, good], len(cal)
    hits = 0
    for _ in range(n_perm):
        p = rng.permutation(pool)
        hits += fpr_at(p[:n], p[n:], cfg) >= observed - 1e-12
    return (hits + 1) / (n_perm + 1)


def recalibrated(cal: np.ndarray, good: np.ndarray, defect: np.ndarray, cfg: Config, rng: np.random.Generator,
                 n_rep: int = N_RECAL) -> tuple[float, float]:
    """Mean (FPR on the other half, recall) when a random half of the good test images joins the calibration set."""
    fprs, recalls = [], []
    for _ in range(n_rep):
        idx = rng.permutation(len(good))
        add, held = good[idx[: len(good) // 2]], good[idx[len(good) // 2:]]
        thr = calibrated_threshold(np.r_[cal, add], cfg, "conformal")
        fprs.append((held > thr).mean())
        recalls.append((defect > thr).mean())
    return float(np.mean(fprs)), float(np.mean(recalls))


def analyze_category(metrics: dict, cfg: Config, rng: np.random.Generator) -> dict:
    labels = np.asarray(metrics["test_images"]["label"])
    seeds, flagged = {}, np.zeros(int((labels == 0).sum()), dtype=int)
    for s, cal in metrics["calibration_scores"].items():
        cal = np.asarray(cal, dtype=float)
        scores = np.asarray(metrics["test_images"]["scores"][s], dtype=float)
        good, defect = scores[labels == 0], scores[labels == 1]
        thr = calibrated_threshold(cal, cfg, "conformal")
        flagged += good > thr
        fpr_r, recall_r = recalibrated(cal, good, defect, cfg, rng)
        seeds[s] = {"threshold": thr, "fpr": float((good > thr).mean()), "recall": float((defect > thr).mean()),
                    "shift_auc": shift_auc(good, cal),
                    "shift_p": float(mannwhitneyu(good, cal, alternative="greater").pvalue),
                    "fpr_p": permutation_p(cal, good, cfg, rng),
                    # where the median good test image falls among the calibration scores (0.5 = no shift)
                    "good_median_cal_quantile": float((cal < np.median(good)).mean()),
                    "fpr_recalibrated": fpr_r, "recall_recalibrated": recall_r}
    mean = {k: float(np.mean([v[k] for v in seeds.values()])) for k in next(iter(seeds.values()))}
    med = {k: float(np.median([v[k] for v in seeds.values()])) for k in ("shift_p", "fpr_p")}
    n_seeds = len(seeds)
    n_cal = len(next(iter(metrics["calibration_scores"].values())))
    k = min(int(np.ceil((n_cal + 1) * cfg.val_threshold_percentile / 100)), n_cal)
    good_names = [f"{i:03d}.png" for i in range(len(flagged))]  # test/good is file-name ordered, 000.png first
    out = {"n_calibration": n_cal, "expected_fpr": (n_cal + 1 - k) / (n_cal + 1),
           "n_good_test": int((labels == 0).sum()), "n_defective_test": int(labels.sum()),
           **{f"mean_{k}": v for k, v in mean.items()}, **{f"median_{k}": v for k, v in med.items()},
           "flagged_good_images": [good_names[i] for i in np.flatnonzero(flagged >= min(FLAG_SEEDS, n_seeds))],
           "seeds": seeds}
    out["verdict"] = verdict(out)
    return out


def verdict(c: dict) -> str:
    shifted = c["mean_shift_auc"] >= SHIFT_AUC and c["median_shift_p"] < 0.05
    excess = c["mean_fpr"] > TARGET
    if c["n_calibration"] < 19 and excess and not shifted:
        return "small n"   # conformal falls back to the max calibration score; few good test images
    if shifted and excess:
        return "shift"
    if shifted:
        return "shift, tail ok"
    if excess and c["median_fpr_p"] < 0.05:
        return "tail outliers"
    if excess:
        return "noise"
    return "ok"


def analyze_run(run_dir: Path, cfg: Config, seed: int) -> dict | None:
    cats = {}
    for cat in CATEGORIES:
        f = run_dir / cat / "metrics.json"
        if not f.exists():
            continue
        m = json.loads(f.read_text())
        if "calibration_scores" not in m:
            return None  # run predates the saved calibration scores
        cats[cat] = analyze_category(m, cfg, np.random.default_rng([seed, CATEGORIES.index(cat)]))
    if not cats:
        return None
    return {"run": str(run_dir), "label": LABELS.get(run_dir.name, str(run_dir)), "categories": cats}


def fmt_p(p: float) -> str:
    return f"{p:.0e}" if p < 0.001 else f"{p:.3f}"


def run_table(r: dict) -> list[str]:
    lines = ["| Category | n cal / good test | Shift AUC | Shift p | Good median at cal quantile | Expected FPR | "
             "FPR | FPR p | Flagged good imgs | FPR → recalibrated | Recall → recalibrated | Verdict |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for cat, c in r["categories"].items():
        b = "**" if c["verdict"] in ("shift", "tail outliers") else ""
        lines.append(f"| {cat} | {c['n_calibration']} / {c['n_good_test']} | {c['mean_shift_auc']:.2f} | "
                     f"{fmt_p(c['median_shift_p'])} | {c['mean_good_median_cal_quantile']:.2f} | "
                     f"{c['expected_fpr']:.3f} | {c['mean_fpr']:.3f} | {fmt_p(c['median_fpr_p'])} | "
                     f"{len(c['flagged_good_images'])} | "
                     f"{c['mean_fpr']:.3f} → {c['mean_fpr_recalibrated']:.3f} | "
                     f"{c['mean_recall']:.3f} → {c['mean_recall_recalibrated']:.3f} | {b}{c['verdict']}{b} |")
    return lines


def summary_table(runs: list[dict]) -> list[str]:
    lines = ["| Run | Expected FPR | Mean FPR | Shifted categories (shift AUC ≥ 0.6, p < 0.05) | "
             "Mean FPR without them | Over 5% FPR, by verdict | Mean FPR, recalibrated | Recall → recalibrated |",
             "|---|---|---|---|---|---|---|---|"]
    for r in runs:
        cs = r["categories"]
        shifted = [k for k, c in cs.items() if c["verdict"].startswith("shift")]
        rest = [c["mean_fpr"] for k, c in cs.items() if k not in shifted]
        over = {}
        for k, c in cs.items():
            if c["mean_fpr"] > TARGET:
                over.setdefault(c["verdict"], []).append(k)
        over_s = "; ".join(f"{v}: {', '.join(ks)}" for v, ks in over.items()) or "none"
        m = {key: np.mean([c[key] for c in cs.values()]) for key in
             ("expected_fpr", "mean_fpr", "mean_fpr_recalibrated", "mean_recall", "mean_recall_recalibrated")}
        lines.append(f"| {r['label']} | {m['expected_fpr']:.3f} | {m['mean_fpr']:.3f} | "
                     f"{', '.join(shifted) or 'none'} | {np.mean(rest):.3f} | {over_s} | "
                     f"{m['mean_fpr_recalibrated']:.3f} | "
                     f"{m['mean_recall']:.3f} → {m['mean_recall_recalibrated']:.3f} |")
    return lines


def markdown(runs: list[dict]) -> str:
    lines = ["# Validation/test score shift and the conformal threshold", "",
             "Good test images vs. the good calibration images (held out from the training folder) that set the "
             f"conformal threshold (target FPR {TARGET:.0%}). Mean over seeds unless noted. Made by "
             "`python -m defect_detection.shift` from the saved metrics.json files; definitions in the module "
             "docstring.", "", "**Summary**", ""]
    lines += summary_table(runs)
    lines += ["", "Verdicts: *shift* = good test images score higher than calibration images in bulk (shift AUC ≥ "
              f"{SHIFT_AUC}, median one-sided Mann-Whitney p < 0.05) and FPR is over {TARGET:.0%}; *shift, tail ok* "
              "= the same bulk shift, but the threshold still holds; *tail outliers* = no bulk shift, but the FPR is "
              "higher than exchangeability allows (median permutation p < 0.05); *small n* = fewer than 19 "
              "calibration images, so the threshold is the largest calibration score; *noise* = FPR over target "
              "but within what exchangeability allows for these sample sizes; *ok* = at or under target.",
              "", "Recalibrated = half of the good test images join the calibration set, FPR measured on the "
              "other half, 200 random halves. It uses test images, so it is a diagnostic of what calibrating on "
              "production-line images would give, not a benchmark number."]
    for r in runs:
        lines += ["", f"**{r['label']}** (`{r['run']}`)", ""] + run_table(r)
        flagged = [f"{cat} ({', '.join(c['flagged_good_images'])})" for cat, c in r["categories"].items()
                   if c["verdict"] != "ok" and c["flagged_good_images"]]
        if flagged:
            lines += ["", f"Good test images flagged in ≥ {FLAG_SEEDS} of 5 seeds, `test/good/`: "
                      + "; ".join(flagged) + "."]
    return "\n".join(lines) + "\n"


def plot(runs: list[dict], categories: list[str], out: Path) -> None:
    """ECDFs of calibration vs. good test scores, seed 0, with the conformal threshold. Rows = runs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange, ink, muted = "#257de0", "#f47230", "#191919", "#666666"
    fig, axes = plt.subplots(len(runs), len(categories), figsize=(2.6 * len(categories), 2.2 * len(runs)),
                             squeeze=False)
    for i, r in enumerate(runs):
        m = {cat: json.loads((Path(r["run"]) / cat / "metrics.json").read_text()) for cat in categories}
        for j, cat in enumerate(categories):
            ax = axes[i, j]
            s = next(iter(m[cat]["calibration_scores"]))
            cal = np.sort(m[cat]["calibration_scores"][s])
            lab = np.asarray(m[cat]["test_images"]["label"])
            good = np.sort(np.asarray(m[cat]["test_images"]["scores"][s])[lab == 0])
            for x, color, name in ((cal, blue, "calibration (good, train folder)"), (good, orange, "good test")):
                ax.step(np.r_[x[0], x], np.r_[0, np.arange(1, len(x) + 1) / len(x)], where="post", color=color,
                        lw=2, label=name)
            thr = r["categories"][cat]["seeds"][s]["threshold"]
            ax.axvline(thr, color=muted, lw=1, ls="--", label="conformal threshold")
            c = r["categories"][cat]
            ax.set_title(f"{cat}: shift AUC {c['seeds'][s]['shift_auc']:.2f}, FPR {c['seeds'][s]['fpr']:.2f}",
                         fontsize=8, color=ink)
            ax.tick_params(labelsize=7, colors=muted)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color("#cccccc")
            ax.grid(axis="y", color="#eeeeee", lw=0.8)
            if j == 0:
                ax.set_ylabel(f"{r['label']}\nshare of images ≤ score", fontsize=8, color=ink)
            if i == len(runs) - 1:
                ax.set_xlabel("image anomaly score", fontsize=8, color=muted)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", default=RUNS)
    p.add_argument("--out", default="results/score_shift")
    p.add_argument("--figure", default="results/score_shift.png", help="empty string to skip the figure")
    p.add_argument("--figure-categories", nargs="+", default=["leather", "carpet", "wood", "zipper", "hazelnut",
                                                              "toothbrush"])
    p.add_argument("--seed", type=int, default=0, help="random seed for the permutations and recalibration halves")
    a = p.parse_args()
    cfg = Config()
    runs = [r for r in (analyze_run(Path(d), cfg, a.seed) for d in a.runs) if r]
    if not runs:
        raise SystemExit(f"no metrics.json with calibration_scores under {a.runs}")
    out = Path(a.out)
    out.with_suffix(".json").write_text(json.dumps({"target_fpr": TARGET, "shift_auc_cutoff": SHIFT_AUC,
                                                    "n_permutations": N_PERM, "n_recalibration_halves": N_RECAL,
                                                    "runs": runs}, indent=2))
    text = markdown(runs)
    out.with_suffix(".md").write_text(text, encoding="utf-8")
    if a.figure:
        plot(runs, a.figure_categories, Path(a.figure))
    print(text)


if __name__ == "__main__":
    main()
