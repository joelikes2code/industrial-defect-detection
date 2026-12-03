"""Anomaly maps and image scores.

Image scores and pixel metrics use the RAW reconstruction error. Min-max normalizing each map first
(as the original notebook did) stretches a clean image's faint noise to the same 0-1 range as a real
defect, destroying exactly the cross-image magnitude the image score needs. Normalize only for display.

Four scoring methods form a 2x2 ablation (Config.score_method picks the reported default):
  map    "raw" = alpha * layer2 error + beta * layer3 error   (layer weights chosen on bottle)
         "std" = mean of the two level errors, each z-scored with statistics of the TRAINING images
  score  "topk"      = mean of the top k% pixels of the map
         "smoothmax" = max of the Gaussian-smoothed map (PatchCore's choice); pixel metrics then use
                       the smoothed map too
"""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

SCORE_METHODS = ("raw_topk", "raw_smoothmax", "std_topk", "std_smoothmax")


def level_errors(
    f2: torch.Tensor, f3: torch.Tensor, r2: torch.Tensor, r3: torch.Tensor, out_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-location reconstruction error of each feature level, upsampled to the image: two [B, H, W]."""
    def level(f, r):
        err = torch.mean((r - f) ** 2, dim=1, keepdim=True)
        return F.interpolate(err, size=(out_size, out_size), mode="bilinear", align_corners=False).squeeze(1)

    return level(f2, r2), level(f3, r3)


def anomaly_map(
    f2: torch.Tensor, f3: torch.Tensor, r2: torch.Tensor, r3: torch.Tensor,
    out_size: int, alpha: float, beta: float,
) -> torch.Tensor:
    """Weighted per-location feature reconstruction error, upsampled to the image: [B, H, W]."""
    e2, e3 = level_errors(f2, f3, r2, r3, out_size)
    return alpha * e2 + beta * e3


@dataclass
class LevelStats:
    """Mean and std of each level's error over all pixels of the training (good) images."""
    mean2: float
    std2: float
    mean3: float
    std3: float


def standardized_map(e2: torch.Tensor, e3: torch.Tensor, stats: LevelStats) -> torch.Tensor:
    """Put both levels on the same scale, then weight them equally: no tuned layer weights."""
    return 0.5 * ((e2 - stats.mean2) / stats.std2 + (e3 - stats.mean3) / stats.std3)


def gaussian_smooth(maps: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of [B, H, W] maps (radius 4 sigma, reflect padding). Differentiable."""
    if sigma <= 0:
        return maps
    radius = max(1, int(4 * sigma + 0.5))
    x = torch.arange(-radius, radius + 1, dtype=maps.dtype, device=maps.device)
    k = torch.exp(-x ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    m = F.pad(maps.unsqueeze(1), (radius, radius, 0, 0), mode="reflect")
    m = F.conv2d(m, k.view(1, 1, 1, -1))
    m = F.pad(m, (0, 0, radius, radius), mode="reflect")
    return F.conv2d(m, k.view(1, 1, -1, 1)).squeeze(1)


def image_scores(maps: torch.Tensor, k_percent: float) -> torch.Tensor:
    """Mean of the top k% values of each raw map: [B, H, W] -> [B]."""
    flat = maps.flatten(1)
    k = max(1, int(flat.shape[1] * k_percent / 100))
    return flat.topk(k, dim=1).values.mean(dim=1)


def method_map(e2: torch.Tensor, e3: torch.Tensor, method: str, stats: LevelStats,
               alpha: float, beta: float, sigma: float) -> torch.Tensor:
    """The anomaly map a scoring method reports, and that its pixel metrics are computed on."""
    if method not in SCORE_METHODS:
        raise ValueError(f"unknown score method {method!r}; expected one of {SCORE_METHODS}")
    base, score = method.split("_")
    maps = standardized_map(e2, e3, stats) if base == "std" else alpha * e2 + beta * e3
    return gaussian_smooth(maps, sigma) if score == "smoothmax" else maps


def method_scores(maps: torch.Tensor, method: str, k_percent: float) -> torch.Tensor:
    """Image scores from a map that `method_map` produced with the same method: [B, H, W] -> [B]."""
    return maps.flatten(1).amax(dim=1) if method.endswith("smoothmax") else image_scores(maps, k_percent)


def normalize_per_image(maps: torch.Tensor) -> torch.Tensor:
    """Min-max each map to [0, 1]. For display, and for the ablation that reproduces the original scoring."""
    flat = maps.flatten(1)
    lo, hi = flat.min(dim=1, keepdim=True).values, flat.max(dim=1, keepdim=True).values
    return ((flat - lo) / (hi - lo + 1e-8)).view_as(maps)


def top_percent_iou(score_map: np.ndarray, mask: np.ndarray, top_percent: float) -> float:
    """IoU between a map's top `top_percent`% pixels and a binary ground-truth mask."""
    pred = score_map >= np.percentile(score_map, 100 - top_percent)
    gt = mask.astype(bool)
    union = np.logical_or(pred, gt).sum()
    return float(np.logical_and(pred, gt).sum() / union) if union else 0.0
