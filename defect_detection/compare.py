"""Paired bootstrap of the image-AUROC difference between two benchmark runs (default: PatchCore minus
reconstruction), from the per-image test scores the runs already saved. No retraining.

Usage:
    python -m defect_detection.compare --img-size 128 256

Writes results/comparison_<img_size>px.{json,md}.

Why paired: both methods score the SAME test images, so resampling one set of images and scoring both methods on it
cancels the part of the uncertainty that comes from which images happen to be in the test set (an image that is
hard for one method tends to be hard for the other). Resampling the two methods independently ignores that and
gives wider intervals; both are reported so the gain is visible.

AUROC as a pair matrix: AUROC = mean over (defective p, good n) pairs of C[p, n] = 1[s_p > s_n] + 0.5 * 1[s_p == s_n].
A bootstrap resample only changes how often each image is drawn, so the resampled AUROC is a weighted mean of the
same matrix: w_p^T C w_n / (n_pos * n_neg), with multinomial counts w. That makes 10,000 resamples a few matrix
products. Averaging C over seeds gives the seed-averaged AUROC, so the interval is for the 5-seed mean and treats the
seeds as fixed: it measures test-sampling uncertainty only (seed spread is reported separately, and is smaller).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from defect_detection.benchmark import CATEGORIES, OBJECTS, TEXTURES


def pair_matrix(labels: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """[seeds, images] scores -> [n_pos, n_neg] pair matrix, averaged over seeds. Its mean is the seed-averaged
    image AUROC (defective = 1 scored above good = 0, ties count half)."""
    scores = np.atleast_2d(scores)
    pos, neg = scores[:, labels == 1], scores[:, labels == 0]
    d = pos[:, :, None] - neg[:, None, :]
    return ((d > 0) + 0.5 * (d == 0)).mean(axis=0)


def _resample_weights(rng: np.random.Generator, n: int, n_boot: int) -> np.ndarray:
    """How often each of n items is drawn in n_boot resamples of size n with replacement: [n_boot, n]."""
    return rng.multinomial(n, np.full(n, 1 / n), size=n_boot).astype(float)


def _boot_auroc(c: np.ndarray, wp: np.ndarray, wn: np.ndarray) -> np.ndarray:
    return np.einsum("bp,pn,bn->b", wp, c, wn) / (c.shape[0] * c.shape[1])


def bootstrap_difference(labels: np.ndarray, scores_a: np.ndarray, scores_b: np.ndarray, n_boot: int = 10000,
                         seed: int = 0) -> dict:
    """AUROC(b) - AUROC(a) with paired and unpaired bootstrap samples. Resampling is stratified (defective and
    good images separately), as in evaluate.bootstrap_auroc_ci, so every resample keeps both classes."""
    rng = np.random.default_rng(seed)
    ca, cb = pair_matrix(labels, scores_a), pair_matrix(labels, scores_b)
    n_pos, n_neg = ca.shape
    wp, wn = _resample_weights(rng, n_pos, n_boot), _resample_weights(rng, n_neg, n_boot)
    paired = _boot_auroc(cb - ca, wp, wn)  # same resample for both methods
    wp2, wn2 = _resample_weights(rng, n_pos, n_boot), _resample_weights(rng, n_neg, n_boot)
    unpaired = _boot_auroc(cb, wp2, wn2) - _boot_auroc(ca, wp, wn)  # independent resamples
    return {"auroc_a": float(ca.mean()), "auroc_b": float(cb.mean()), "diff": float(cb.mean() - ca.mean()),
            "paired_samples": paired, "unpaired_samples": unpaired}


def interval(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    tail = (1 - level) / 2 * 100
    return float(np.percentile(samples, tail)), float(np.percentile(samples, 100 - tail))


def verdict(low: float, high: float, name_a: str, name_b: str) -> str:
    if low > 0:
        return f"{name_b} better"
    if high < 0:
        return f"{name_a} better"
    return "no clear difference"


def _load(run_dir: Path, category: str) -> dict:
    return json.loads((run_dir / category / "metrics.json").read_text())["test_images"]


def compare_runs(dir_a: Path, dir_b: Path, categories: list[str], n_boot: int = 10000, seed: int = 0,
                 name_a: str = "reconstruction", name_b: str = "PatchCore") -> dict:
    rows, paired_means, unpaired_means = {}, [], []
    for i, cat in enumerate(categories):
        a, b = _load(dir_a, cat), _load(dir_b, cat)
        if a["label"] != b["label"] or a["defect_type"] != b["defect_type"]:
            raise ValueError(f"{cat}: the two runs did not score the same test images in the same order")
        seeds = sorted(set(a["scores"]) & set(b["scores"]), key=int)
        labels = np.asarray(a["label"])
        r = bootstrap_difference(labels, np.array([a["scores"][s] for s in seeds]),
                                 np.array([b["scores"][s] for s in seeds]), n_boot, seed + i)
        paired_means.append(r.pop("paired_samples"))
        unpaired_means.append(r.pop("unpaired_samples"))
        r["paired_ci95"], r["unpaired_ci95"] = interval(paired_means[-1]), interval(unpaired_means[-1])
        r["verdict"] = verdict(*r["paired_ci95"], name_a, name_b)
        r["seeds"] = [int(s) for s in seeds]
        rows[cat] = r
    # Categories are independent test sets, so averaging their resamples gives the interval of the mean difference.
    mean_paired, mean_unpaired = np.mean(paired_means, axis=0), np.mean(unpaired_means, axis=0)
    mean = {"auroc_a": float(np.mean([r["auroc_a"] for r in rows.values()])),
            "auroc_b": float(np.mean([r["auroc_b"] for r in rows.values()])),
            "diff": float(np.mean([r["diff"] for r in rows.values()])),
            "paired_ci95": interval(mean_paired), "unpaired_ci95": interval(mean_unpaired)}
    mean["verdict"] = verdict(*mean["paired_ci95"], name_a, name_b)
    return {"a": str(dir_a), "b": str(dir_b), "name_a": name_a, "name_b": name_b, "n_boot": n_boot,
            "categories": rows, "mean": mean}


def markdown(result: dict, img_size: int) -> str:
    na, nb = result["name_a"], result["name_b"]
    lines = [f"Image AUROC, {nb} minus {na}, MVTec AD {img_size}×{img_size}, seed-averaged. 95% intervals from "
             f"{result['n_boot']} stratified bootstrap resamples of the test images: paired (both methods on the "
             f"same resample) and, for comparison, unpaired. The verdict uses the paired interval.", "",
             f"| Category | {na} | {nb} | Difference | Paired 95% CI | Unpaired 95% CI | Verdict |",
             "|---|---|---|---|---|---|---|"]

    def row(name, r):
        p, u = r["paired_ci95"], r["unpaired_ci95"]
        return (f"| {name} | {r['auroc_a']:.3f} | {r['auroc_b']:.3f} | {r['diff']:+.3f} | "
                f"{p[0]:+.3f} to {p[1]:+.3f} | {u[0]:+.3f} to {u[1]:+.3f} | {r['verdict']} |")

    cats = result["categories"]
    for group, members in (("Textures", TEXTURES), ("Objects", OBJECTS)):
        present = [c for c in members if c in cats]
        if present:
            lines.append(f"| *{group}* |" + " |" * 6)
            lines += [row(c, cats[c]) for c in present]
    lines.append(row("**Mean**", result["mean"]))
    counts = {}
    for r in cats.values():
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    widths = [(r["paired_ci95"][1] - r["paired_ci95"][0], r["unpaired_ci95"][1] - r["unpaired_ci95"][0])
              for r in cats.values()]
    lines += ["", "Verdicts: " + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())) + ".",
              f"Median CI width: paired {np.median([w[0] for w in widths]):.3f}, "
              f"unpaired {np.median([w[1] for w in widths]):.3f}."]
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--img-size", type=int, nargs="+", default=[128, 256])
    p.add_argument("--results", default="results")
    p.add_argument("--categories", nargs="+", default=CATEGORIES)
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    root = Path(a.results)
    for size in a.img_size:
        result = compare_runs(root / f"{size}px", root / f"patchcore_{size}px", a.categories, a.n_boot, a.seed)
        (root / f"comparison_{size}px.json").write_text(json.dumps(result, indent=2))
        text = markdown(result, size)
        (root / f"comparison_{size}px.md").write_text(text, encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()
