"""Train and evaluate over several seeds; write metrics and figures.

Usage:
    python -m defect_detection.run --data-root data/mvtec_anomaly_detection --category bottle --seeds 0 1 2 3 4
"""
import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from defect_detection.config import Config
from defect_detection.data import MVTecCategory
from defect_detection.evaluate import (THRESHOLD_RULES, compute_level_maps, evaluate, headline_metrics, level_stats,
                                       maps_for, saliency_maps, scores_for, synthetic_selection)
from defect_detection.model import FrozenResNet18Features
from defect_detection.patchcore import PatchCore
from defect_detection.synthetic import CutPasteSet
from defect_detection.train import HOLDOUTS, extract_features, split_holdout, split_indices, train_decoders
from defect_detection.visualize import plot_examples, plot_roc


METHODS = ("reconstruction", "patchcore")


def parse_args() -> tuple[Config, list[int], Path, str]:
    defaults = Config()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=defaults.data_root)
    p.add_argument("--category", default=defaults.category)
    p.add_argument("--img-size", type=int, default=defaults.img_size)
    p.add_argument("--epochs", type=int, default=defaults.epochs)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--holdout", choices=HOLDOUTS, default=defaults.holdout)
    p.add_argument("--threshold-rule", choices=THRESHOLD_RULES, default=defaults.threshold_rule)
    p.add_argument("--method", choices=METHODS, default="reconstruction")
    p.add_argument("--out", default="results")
    a = p.parse_args()
    cfg = Config(data_root=a.data_root, category=a.category, img_size=a.img_size, epochs=a.epochs,
                 holdout=a.holdout, threshold_rule=a.threshold_rule)
    return cfg, a.seeds, Path(a.out) / a.category, a.method


def summarize(per_seed: dict[int, dict]) -> dict:
    keys = next(iter(per_seed.values())).keys()
    return {k: {"mean": float(np.mean([m[k] for m in per_seed.values()])),
                "std": float(np.std([m[k] for m in per_seed.values()], ddof=1)) if len(per_seed) > 1 else 0.0}
            for k in keys}


def main() -> None:
    cfg, seeds, out_dir, method = parse_args()
    run_category(cfg, seeds, out_dir, method=method)


def run_category(cfg: Config, seeds: list[int], out_dir: Path, encoder: FrozenResNet18Features | None = None,
                 method: str = "reconstruction") -> dict:
    """Train + evaluate one category over `seeds`; write metrics.json and figures to `out_dir`.
    Returns the summary dict. Pass `encoder` to reuse an already-loaded backbone across categories.
    `method` is one of METHODS: the reconstruction model, or the PatchCore baseline on the same features."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; expected one of {METHODS}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} method={method} category={cfg.category} img_size={cfg.img_size} seeds={seeds}")

    train_set = MVTecCategory(cfg.data_root, cfg.category, "train", cfg.img_size)
    test_set = MVTecCategory(cfg.data_root, cfg.category, "test", cfg.img_size)
    labels = test_set.labels
    masks = torch.stack([test_set[i][2] for i in range(len(test_set))])
    print(f"train={len(train_set)} (all good) | test={len(test_set)} ({int(labels.sum())} defective, "
          f"{int((labels == 0).sum())} good)")

    t0 = time.time()
    encoder = encoder if encoder is not None else FrozenResNet18Features(pretrained=True).to(device)
    train_feats = extract_features(encoder, train_set, device)
    test_feats = extract_features(encoder, test_set, device)
    print(f"features extracted once in {time.time() - t0:.1f}s")

    per_seed, scores_by_seed, val_scores_by_seed, training = {}, {}, {}, {}
    for seed in seeds:
        t0 = time.time()
        tr_idx, va_idx = split_indices(len(train_feats), cfg.val_split, seed)
        stop_idx, cal_idx = split_holdout(va_idx, cfg.holdout)
        # stop_part picks the best epoch; val_part (calibration) sets the threshold and the score selection.
        # With holdout="shared" they are the same images.
        train_part, stop_part, val_part = (train_feats.subset(i) for i in (tr_idx, stop_idx, cal_idx))
        if method == "patchcore":
            pc = PatchCore(cfg.patchcore_coreset_ratio, seed, device).fit(train_part)
            maps, scores = PatchCore.maps_and_scores(pc.patch_scores(test_feats), cfg.img_size, cfg.smooth_sigma)
            _, val_scores = PatchCore.maps_and_scores(pc.patch_scores(val_part), cfg.img_size, cfg.smooth_sigma)
            val_scores = val_scores.numpy()
            per_seed[seed] = headline_metrics(maps, scores.numpy(), val_scores, labels, masks, cfg)
            sal, map_title, note = None, "PatchCore nearest-patch distance", f"bank {len(pc.bank)} patches"
            training[seed] = {"memory_bank_size": len(pc.bank), "n_calibration": len(cal_idx)}
        else:
            result = train_decoders(train_part, stop_part, cfg, seed, device)
            stats = level_stats(result.model, train_part, cfg, device)
            test_lm = compute_level_maps(result.model, test_feats, cfg, device)
            val_lm = compute_level_maps(result.model, val_part, cfg, device)
            sal = saliency_maps(encoder, result.model, test_set, stats, cfg, device)
            per_seed[seed] = evaluate(test_lm, val_lm, stats, labels, masks, cfg, saliency=sal)
            # Label-free choice of score method: good validation images vs. their CutPaste twins.
            synth = extract_features(encoder, CutPasteSet(train_set, cal_idx.tolist(), seed), device)
            selection, chosen = synthetic_selection(val_lm, compute_level_maps(result.model, synth, cfg, device),
                                                    stats, cfg)
            per_seed[seed].update(selection)
            per_seed[seed]["image_auroc_val_selected"] = per_seed[seed][f"image_auroc_{chosen}"]
            per_seed[seed]["pixel_auroc_val_selected"] = per_seed[seed][f"pixel_auroc_{chosen}"]
            maps = maps_for(test_lm, cfg.score_method, stats, cfg)
            scores = scores_for(maps, cfg.score_method, cfg)
            val_scores = scores_for(maps_for(val_lm, cfg.score_method, stats, cfg), cfg.score_method, cfg).numpy()
            map_title = "Feature-reconstruction error"
            note = f"best epoch {result.best_epoch}/{len(result.val_loss)} | val-selected {chosen}"
            training[seed] = {"best_epoch": result.best_epoch, "epochs_run": len(result.val_loss),
                              "best_val_loss": result.best_val_loss, "level_stats": asdict(stats),
                              "selected_method": chosen, "holdout": cfg.holdout,
                              "n_early_stopping": len(stop_idx), "n_calibration": len(cal_idx),
                              "train_loss": result.train_loss, "val_loss": result.val_loss}
        scores_by_seed[seed] = scores.numpy()
        val_scores_by_seed[seed] = val_scores
        m = per_seed[seed]
        print(f"seed {seed}: image AUROC {m['image_auroc']:.4f} | pixel AUROC {m['pixel_auroc']:.4f} | "
              f"IoU {m['iou_top_percent_defects']:.3f} | {note} | {time.time() - t0:.1f}s")

        if seed == seeds[0]:
            # Figures from the first seed: 4 defective images (one per type where possible) + 2 good.
            by_type = {}
            for i, (_, t) in enumerate(test_set.samples):
                by_type.setdefault(t, []).append(i)
            picks = [idxs[0] for t, idxs in by_type.items() if t != "good"][:4] + by_type.get("good", [])[:2]
            plot_examples(test_set, picks, maps, sal, scores_by_seed[seed], per_seed[seed]["val_threshold"],
                          out_dir / "examples.png", map_title=map_title)

    plot_roc(labels, scores_by_seed, {s: m["image_auroc"] for s, m in per_seed.items()}, out_dir / "roc.png")
    summary = summarize(per_seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps({
        "method": method, "config": asdict(cfg), "seeds": seeds, "device": str(device),
        "test_set": {"n": len(test_set), "defective": int(labels.sum()), "good": int((labels == 0).sum())},
        "summary": summary, "per_seed": per_seed, "training": training,
        # Per-image test scores of the reported method, so later analyses (bootstrap, per-defect-type
        # breakdowns, method comparisons) need no rerun.
        "test_images": {"defect_type": [t for _, t in test_set.samples], "label": labels.tolist(),
                        "scores": {str(s): v.tolist() for s, v in scores_by_seed.items()}},
        # Scores of the good calibration images that set the threshold, so any threshold rule can be recomputed.
        "calibration_scores": {str(s): v.tolist() for s, v in val_scores_by_seed.items()},
    }, indent=2))

    print(f"\n{cfg.category}: mean +/- std over {len(seeds)} seeds")
    for k, v in summary.items():
        print(f"  {k:45s} {v['mean']:.4f} +/- {v['std']:.4f}")
    print(f"-> {out_dir}")
    return summary


if __name__ == "__main__":
    main()
