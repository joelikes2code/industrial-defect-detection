"""Image- and pixel-level evaluation, plus gradient saliency.

No threshold is ever fitted on test labels: AUROC needs none, and the one decision threshold reported
comes from the held-out GOOD validation images (a split-conformal quantile by default, see
Config.threshold_rule). The level standardization statistics come from the
training images, so the validation images used for the threshold stay untouched by the scoring.
"""
from dataclasses import dataclass

import numpy as np
import torch
from scipy.ndimage import label as connected_components
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from defect_detection.config import Config
from defect_detection.data import MVTecCategory
from defect_detection.model import FeatureReconstructor, FrozenResNet18Features
from defect_detection.scoring import (SCORE_METHODS, LevelStats, image_scores, level_errors, method_map,
                                      method_scores, normalize_per_image, top_percent_iou)
from defect_detection.train import Features


@dataclass
class LevelMaps:
    """Upsampled per-level reconstruction errors, [N, H, W] each: every scoring method is built from these."""
    e2: torch.Tensor
    e3: torch.Tensor


def _batches(feats: Features, batch_size: int, device: torch.device):
    for i in range(0, len(feats), batch_size):
        yield feats.f2[i:i + batch_size].to(device), feats.f3[i:i + batch_size].to(device)


@torch.no_grad()
def compute_level_maps(model: FeatureReconstructor, feats: Features, cfg: Config, device: torch.device,
                       batch_size: int = 64) -> LevelMaps:
    e2s, e3s = [], []
    for f2, f3 in _batches(feats, batch_size, device):
        e2, e3 = level_errors(f2, f3, *model(f2, f3), cfg.img_size)
        e2s.append(e2.cpu())
        e3s.append(e3.cpu())
    return LevelMaps(torch.cat(e2s), torch.cat(e3s))


@torch.no_grad()
def level_stats(model: FeatureReconstructor, feats: Features, cfg: Config, device: torch.device,
                batch_size: int = 64) -> LevelStats:
    """Mean and std of each level's error over every pixel of `feats` (the training images), streamed."""
    n, s2, q2, s3, q3 = 0, 0.0, 0.0, 0.0, 0.0
    for f2, f3 in _batches(feats, batch_size, device):
        e2, e3 = (e.double() for e in level_errors(f2, f3, *model(f2, f3), cfg.img_size))
        n += e2.numel()
        s2, q2 = s2 + e2.sum().item(), q2 + (e2 ** 2).sum().item()
        s3, q3 = s3 + e3.sum().item(), q3 + (e3 ** 2).sum().item()
    m2, m3 = s2 / n, s3 / n
    std = lambda q, m: max((q / n - m ** 2) ** 0.5, 1e-12)  # noqa: E731
    return LevelStats(m2, std(q2, m2), m3, std(q3, m3))


def maps_for(lm: LevelMaps, method: str, stats: LevelStats, cfg: Config) -> torch.Tensor:
    return method_map(lm.e2, lm.e3, method, stats, cfg.alpha, cfg.beta, cfg.smooth_sigma)


def scores_for(maps: torch.Tensor, method: str, cfg: Config) -> torch.Tensor:
    return method_scores(maps, method, cfg.k_percent)


def saliency_maps(encoder: FrozenResNet18Features, model: FeatureReconstructor, dataset: MVTecCategory,
                  stats: LevelStats, cfg: Config, device: torch.device, batch_size: int = 16) -> torch.Tensor:
    """|d image_score / d input| for the default score method, max over RGB: [N, H, W].

    Batched backward is exact here: encoder and decoders are in eval mode, so images do not interact,
    and the gradient of a sum of per-image scores w.r.t. one image is that image's own gradient.
    """
    out = []
    for images, _, _ in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        images = images.to(device).requires_grad_(True)
        f2, f3 = encoder(images)
        e2, e3 = level_errors(f2, f3, *model(f2, f3), cfg.img_size)
        maps = method_map(e2, e3, cfg.score_method, stats, cfg.alpha, cfg.beta, cfg.smooth_sigma)
        scores_for(maps, cfg.score_method, cfg).sum().backward()
        out.append(images.grad.abs().amax(dim=1).cpu())
    return torch.cat(out)


def aupro(maps: np.ndarray, masks: np.ndarray, max_fpr: float = 0.3) -> float:
    """Area under the per-region-overlap (PRO) curve up to `max_fpr`, normalized to [0, 1]: the MVTec AD
    localization metric (Bergmann et al., IJCV 2021).

    Pixel AUROC is dominated by large defects, since they hold most defective pixels. Here every connected
    ground-truth region (8-connectivity, per image) counts equally: PRO(t) is the mean over regions of the
    share of the region above threshold t, plotted against the false-positive rate on normal pixels.
    The curve is exact: all pixels are sorted once instead of sampling thresholds. A random map scores
    max_fpr / 2 (0.15 at max_fpr = 0.3), not 0.5 as for AUROC.
    """
    pro_w = np.zeros(maps.size)
    n_regions = 0
    offset = 0
    for mask in masks:
        labeled, n = connected_components(mask, structure=np.ones((3, 3)))
        if n:
            sizes = np.bincount(labeled.ravel())
            region = labeled.ravel()
            pro_w[offset:offset + region.size] = np.where(region > 0, 1.0 / sizes[region], 0.0)
        n_regions += n
        offset += mask.size
    if n_regions == 0:
        return float("nan")
    pro_w /= n_regions
    normal = masks.ravel() == 0
    fpr_w = normal / normal.sum()

    scores = maps.ravel()
    order = np.argsort(-scores, kind="stable")
    fpr, pro = np.cumsum(fpr_w[order]), np.cumsum(pro_w[order])
    s = scores[order]
    last_of_tie = np.r_[s[1:] != s[:-1], True]  # one curve point per distinct threshold
    fpr, pro = np.r_[0.0, fpr[last_of_tie]], np.r_[0.0, pro[last_of_tie]]

    i = np.searchsorted(fpr, max_fpr, side="right")  # fpr[i-1] <= max_fpr < fpr[i]
    if i < len(fpr):
        pro_cut = pro[i - 1] + (pro[i] - pro[i - 1]) * (max_fpr - fpr[i - 1]) / (fpr[i] - fpr[i - 1])
        fpr, pro = np.r_[fpr[:i], max_fpr], np.r_[pro[:i], pro_cut]
    return float(np.sum(np.diff(fpr) * (pro[1:] + pro[:-1]) / 2) / max_fpr)  # trapezoid rule


def bootstrap_auroc_ci(labels: np.ndarray, scores: np.ndarray, n_boot: int = 1000, seed: int = 0,
                       level: float = 0.95) -> tuple[float, float]:
    """Percentile interval of image AUROC over test images resampled with replacement, separately within
    the defective and the good images (so every resample keeps both classes). This is the test-SAMPLING
    uncertainty, which seed-to-seed std does not capture."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    aucs = []
    for _ in range(n_boot):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        aucs.append(roc_auc_score(labels[idx], scores[idx]))
    tail = (1 - level) / 2 * 100
    return float(np.percentile(aucs, tail)), float(np.percentile(aucs, 100 - tail))


def synthetic_selection(val: LevelMaps, synth: LevelMaps, stats: LevelStats, cfg: Config) -> tuple[dict, str]:
    """AUROC of every score method on good validation images vs. their CutPaste twins, and the method
    with the best one (ties go to cfg.score_method). Uses no real defect and no test image."""
    labels = np.r_[np.zeros(len(val.e2)), np.ones(len(synth.e2))]
    out = {}
    for m in SCORE_METHODS:
        s = np.r_[scores_for(maps_for(val, m, stats, cfg), m, cfg).numpy(),
                  scores_for(maps_for(synth, m, stats, cfg), m, cfg).numpy()]
        out[f"synthetic_val_auroc_{m}"] = float(roc_auc_score(labels, s))
    best = max(SCORE_METHODS, key=lambda m: (out[f"synthetic_val_auroc_{m}"], m == cfg.score_method))
    return out, best


THRESHOLD_RULES = ("conformal", "percentile")


def calibrated_threshold(val_scores: np.ndarray, cfg: Config, rule: str | None = None) -> float:
    """Decision threshold from good calibration scores; an image is flagged when its score is ABOVE it.
    See Config.threshold_rule. `rule` overrides cfg.threshold_rule."""
    rule = rule or cfg.threshold_rule
    s = np.sort(np.asarray(val_scores, dtype=float))
    if rule == "percentile":
        return float(np.percentile(s, cfg.val_threshold_percentile))
    if rule == "conformal":
        n = len(s)
        k = int(np.ceil((n + 1) * cfg.val_threshold_percentile / 100))  # 1-based rank
        return float(s[min(k, n) - 1])
    raise ValueError(f"unknown threshold rule {rule!r}; expected one of {THRESHOLD_RULES}")


def threshold_metrics(scores: np.ndarray, val_scores: np.ndarray, labels: np.ndarray, cfg: Config,
                      rule: str | None = None) -> dict:
    """Threshold, defect recall and good-image false-positive rate on the test set for one threshold rule."""
    defect = labels == 1
    threshold = calibrated_threshold(val_scores, cfg, rule)
    pred = scores > threshold
    return {"val_threshold": threshold,
            "defect_recall_at_val_threshold": float(pred[defect].mean()),
            "good_false_positive_rate_at_val_threshold": float(pred[~defect].mean())}


def headline_metrics(maps: torch.Tensor, scores: np.ndarray, val_scores: np.ndarray, labels: np.ndarray,
                     masks: torch.Tensor, cfg: Config) -> dict:
    """Image/pixel AUROC, localization IoU and validation-threshold metrics. Shared by every method, so the
    reconstruction model and the PatchCore baseline are scored by identical code."""
    defect = labels == 1
    gt = masks.numpy()
    ci_low, ci_high = bootstrap_auroc_ci(labels, scores)
    return {
        "image_auroc": float(roc_auc_score(labels, scores)),
        "image_auroc_ci95_low": ci_low,
        "image_auroc_ci95_high": ci_high,
        "pixel_auroc": float(roc_auc_score(gt.ravel(), maps.numpy().ravel())),
        "aupro_30": aupro(maps.numpy(), gt),
        "iou_top_percent_defects": float(np.mean([
            top_percent_iou(m, g, cfg.iou_top_percent) for m, g in zip(maps.numpy()[defect], gt[defect], strict=True)
        ])),
        **threshold_metrics(scores, val_scores, labels, cfg),
        # Every rule, under its own name, so a run can be compared with runs made under the other rule.
        **{f"{k}_{rule}": v for rule in THRESHOLD_RULES for k, v in threshold_metrics(scores, val_scores, labels, cfg,
                                                                                      rule).items()},
    }


def evaluate(test: LevelMaps, val: LevelMaps, stats: LevelStats, labels: np.ndarray, masks: torch.Tensor,
             cfg: Config, saliency: torch.Tensor | None = None) -> dict:
    """Headline metrics for cfg.score_method, plus image/pixel AUROC of every method as ablations."""
    defect = labels == 1
    gt = masks.numpy()
    gt_flat = gt.ravel()

    maps = maps_for(test, cfg.score_method, stats, cfg)
    scores = scores_for(maps, cfg.score_method, cfg).numpy()
    val_scores = scores_for(maps_for(val, cfg.score_method, stats, cfg), cfg.score_method, cfg).numpy()
    metrics = headline_metrics(maps, scores, val_scores, labels, masks, cfg)
    for method in SCORE_METHODS:
        m_maps = maps if method == cfg.score_method else maps_for(test, method, stats, cfg)
        metrics[f"image_auroc_{method}"] = float(roc_auc_score(labels, scores_for(m_maps, method, cfg).numpy()))
        metrics[f"pixel_auroc_{method}"] = float(roc_auc_score(gt_flat, m_maps.numpy().ravel()))
    # The original notebook's scoring: top-k of per-image min-max-normalized raw maps.
    raw = maps_for(test, "raw_topk", stats, cfg)
    metrics["image_auroc_normalized_maps"] = float(roc_auc_score(
        labels, image_scores(normalize_per_image(raw), cfg.k_percent).numpy()))

    if saliency is not None:
        sal = saliency.numpy()
        metrics["saliency_pixel_auroc"] = float(roc_auc_score(gt_flat, sal.ravel()))
        metrics["saliency_aupro_30"] = aupro(sal, gt)
        metrics["saliency_iou_top_percent_defects"] = float(np.mean([
            top_percent_iou(s, g, cfg.iou_top_percent) for s, g in zip(sal[defect], gt[defect], strict=True)
        ]))
    return metrics
