"""Run every MVTec AD category (one model per category, the standard protocol) and tabulate results.

Usage:
    python -m defect_detection.benchmark --data-root data/mvtec_anomaly_detection --img-size 128 --seeds 0 1 2 3 4

Writes results/<img_size>px/<category>/{metrics.json, examples.png, roc.png} plus
results/<img_size>px/summary.{json,md}.
"""
import argparse
import json
import time
from pathlib import Path

import torch

from defect_detection.config import Config
from defect_detection.model import FrozenResNet18Features
from defect_detection.evaluate import THRESHOLD_RULES
from defect_detection.run import METHODS, run_category
from defect_detection.scoring import SCORE_METHODS
from defect_detection.train import HOLDOUTS

TEXTURES = ["carpet", "grid", "leather", "tile", "wood"]
OBJECTS = ["bottle", "cable", "capsule", "hazelnut", "metal_nut", "pill", "screw", "toothbrush", "transistor",
           "zipper"]
CATEGORIES = TEXTURES + OBJECTS
CI = "image_auroc_ci95"  # pseudo-key: cell shows the bootstrap interval, averaged over seeds
TABLE_METRICS = [("image_auroc", "Image AUROC"), (CI, "Image AUROC 95% CI (test sampling)"),
                 ("pixel_auroc", "Pixel AUROC"), ("aupro_30", "AUPRO@0.3"),
                 ("iou_top_percent_defects", "IoU (top 5%)"), ("saliency_pixel_auroc", "Saliency pixel AUROC"),
                 ("saliency_aupro_30", "Saliency AUPRO@0.3"),
                 ("defect_recall_at_val_threshold", "Recall @ val thr"),
                 ("good_false_positive_rate_at_val_threshold", "FPR @ val thr")]
ABLATION_METRICS = [(f"{kind}_auroc_{m}", f"{kind.capitalize()} {m}") for kind in ("image", "pixel")
                    for m in SCORE_METHODS]
SELECTION_METRICS = ([(f"synthetic_val_auroc_{m}", f"Synthetic val {m}") for m in SCORE_METHODS]
                     + [("image_auroc_val_selected", "Test image AUROC, val-selected"),
                        ("image_auroc", f"Test image AUROC, fixed default ({Config.score_method})")])


def _table(summaries: dict[str, dict], metrics: list[tuple[str, str]]) -> list[str]:
    def cell(s, k):
        if k == CI:
            return f"{s[CI + '_low']['mean']:.3f}–{s[CI + '_high']['mean']:.3f}"
        return f"{s[k]['mean']:.3f} ± {s[k]['std']:.3f}"

    def mean_cell(k):
        # Per-category CIs do not average into a CI of the category mean, so leave that cell empty.
        return "—" if k == CI else f"**{sum(s[k]['mean'] for s in summaries.values()) / len(summaries):.3f}**"

    lines = ["| Category | " + " | ".join(name for _, name in metrics) + " |", "|---|" + "---|" * len(metrics)]
    for group, cats in (("Textures", TEXTURES), ("Objects", OBJECTS)):
        present = [c for c in cats if c in summaries]
        if not present:
            continue
        lines.append(f"| *{group}* |" + " |" * len(metrics))
        lines += [f"| {c} | " + " | ".join(cell(summaries[c], k) for k, _ in metrics) + " |" for c in present]
    # Mean over categories of the per-category means (the standard MVTec headline number).
    lines.append("| **Mean** | " + " | ".join(mean_cell(k) for k, _ in metrics) + " |")
    return lines


def markdown_table(summaries: dict[str, dict], seeds: list[int], img_size: int,
                   method: str = "reconstruction", epochs: int = Config.epochs, holdout: str = Config.holdout,
                   threshold_rule: str = Config.threshold_rule) -> str:
    holdout_note = "" if holdout == Config.holdout else f" Held-out images: `{holdout}`."
    holdout_note += f" Threshold rule: `{threshold_rule}`."
    if method == "patchcore":
        head = f"PatchCore baseline (same ResNet18 layer2+layer3 features), MVTec AD, {img_size}×{img_size}"
        lines = [f"{head}, mean ± std over seeds {seeds}.{holdout_note}", ""]
        return "\n".join(lines + _table(summaries, [m for m in TABLE_METRICS if "saliency" not in m[0]])) + "\n"
    lines = [f"MVTec AD, {img_size}×{img_size}, mean ± std over seeds {seeds}. "
             f"Score method: `{Config.score_method}`. Epoch cap / cosine length: {epochs}.{holdout_note}", ""]
    lines += _table(summaries, TABLE_METRICS)
    lines += ["", "Scoring ablation (same trained decoders, AUROC of each score method):", ""]
    lines += _table(summaries, ABLATION_METRICS)
    lines += ["", "Label-free selection: AUROC on good validation images vs. their CutPaste twins, and the real "
              "test AUROC of the method each seed selected:", ""]
    lines += _table(summaries, SELECTION_METRICS)
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=Config.data_root)
    p.add_argument("--img-size", type=int, default=Config.img_size)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--categories", nargs="+", default=CATEGORIES)
    p.add_argument("--method", choices=METHODS, default="reconstruction")
    p.add_argument("--epochs", type=int, default=Config.epochs, help="cap and cosine-schedule length")
    p.add_argument("--holdout", choices=HOLDOUTS, default=Config.holdout, help="see Config.holdout")
    p.add_argument("--threshold-rule", choices=THRESHOLD_RULES, default=Config.threshold_rule,
                   help="see Config.threshold_rule")
    p.add_argument("--out", default="results")
    p.add_argument("--resume", action="store_true",
                   help="keep categories already in this run's summary.json (same seeds) and skip them")
    a = p.parse_args()

    # results/128px/ for the reconstruction model (the paths the README links), results/patchcore_128px/ etc.
    out_root = Path(a.out) / (f"{a.img_size}px" if a.method == "reconstruction" else f"{a.method}_{a.img_size}px")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = FrozenResNet18Features(pretrained=True).to(device)
    summaries, timings = {}, {}
    if a.resume and (out_root / "summary.json").exists():
        prev = json.loads((out_root / "summary.json").read_text())
        settings = {"method": a.method, "seeds": a.seeds, "epochs": a.epochs, "holdout": a.holdout,
                    "threshold_rule": a.threshold_rule}
        # Runs made before a setting existed used that setting's default AT THE TIME, not today's.
        legacy = {"epochs": 100, "holdout": "shared", "threshold_rule": "percentile"}
        old = legacy | {k: prev[k] for k in settings if k in prev}
        if old != settings:
            raise SystemExit(f"--resume: {out_root}/summary.json was made with {old}, this run is {settings}; "
                             f"not mixing them. Use another --out.")
        summaries, timings = prev["summary"], prev["seconds_per_category"]
        print(f"resuming: {sorted(summaries)} already done")
    for cat in a.categories:
        if cat in summaries:
            continue
        t0 = time.time()
        cfg = Config(data_root=a.data_root, category=cat, img_size=a.img_size, epochs=a.epochs, holdout=a.holdout,
                     threshold_rule=a.threshold_rule)
        summaries[cat] = run_category(cfg, a.seeds, out_root / cat, encoder=encoder, method=a.method)
        timings[cat] = round(time.time() - t0, 1)
        # Rewrite the summary after every category, so a run cut short still leaves usable results.
        out_root.mkdir(parents=True, exist_ok=True)
        (out_root / "summary.json").write_text(json.dumps(
            {"method": a.method, "img_size": a.img_size, "seeds": a.seeds, "epochs": a.epochs,
             "holdout": a.holdout, "threshold_rule": a.threshold_rule, "device": str(device),
             "seconds_per_category": timings, "summary": summaries}, indent=2))
        (out_root / "summary.md").write_text(markdown_table(summaries, a.seeds, a.img_size, a.method,
                                                            a.epochs, a.holdout, a.threshold_rule),
                                       encoding="utf-8")

    print("\n" + markdown_table(summaries, a.seeds, a.img_size, a.method, a.epochs, a.holdout,
                                    a.threshold_rule))
    print(f"total {sum(timings.values()) / 60:.1f} min -> {out_root}")


if __name__ == "__main__":
    main()
