"""Anomaly maps and image scores.

Image scores and pixel metrics use the RAW reconstruction error. Min-max normalizing each map first
(as the original notebook did) stretches a clean image's faint noise to the same 0-1 range as a real
defect, destroying exactly the cross-image magnitude the image score needs. Normalize only for display.
"""
import numpy as np
import torch
import torch.nn.functional as F


def anomaly_map(
    f2: torch.Tensor, f3: torch.Tensor, r2: torch.Tensor, r3: torch.Tensor,
    out_size: int, alpha: float, beta: float,
) -> torch.Tensor:
    """Weighted per-location feature reconstruction error, upsampled to the image: [B, H, W]."""
    def level(f, r):
        err = torch.mean((r - f) ** 2, dim=1, keepdim=True)
        return F.interpolate(err, size=(out_size, out_size), mode="bilinear", align_corners=False)

    return (alpha * level(f2, r2) + beta * level(f3, r3)).squeeze(1)


def image_scores(maps: torch.Tensor, k_percent: float) -> torch.Tensor:
    """Mean of the top k% values of each raw map: [B, H, W] -> [B]."""
    flat = maps.flatten(1)
    k = max(1, int(flat.shape[1] * k_percent / 100))
    return flat.topk(k, dim=1).values.mean(dim=1)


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
