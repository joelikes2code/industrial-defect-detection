"""Image- and pixel-level evaluation, plus gradient saliency.

No threshold is ever fitted on test labels: AUROC needs none, and the one decision threshold reported
comes from the held-out GOOD validation images.
"""
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from defect_detection.config import Config
from defect_detection.data import MVTecCategory
from defect_detection.model import FeatureReconstructor, FrozenResNet18Features
from defect_detection.scoring import anomaly_map, image_scores, normalize_per_image, top_percent_iou
from defect_detection.train import Features


@torch.no_grad()
def compute_maps(model: FeatureReconstructor, feats: Features, cfg: Config, device: torch.device) -> torch.Tensor:
    f2, f3 = feats.f2.to(device), feats.f3.to(device)
    r2, r3 = model(f2, f3)
    return anomaly_map(f2, f3, r2, r3, cfg.img_size, cfg.alpha, cfg.beta).cpu()


def saliency_maps(encoder: FrozenResNet18Features, model: FeatureReconstructor, dataset: MVTecCategory,
                  cfg: Config, device: torch.device, batch_size: int = 16) -> torch.Tensor:
    """|d image_score / d input|, max over RGB: [N, H, W].

    Batched backward is exact here: encoder and decoders are in eval mode, so images do not interact,
    and the gradient of a sum of per-image scores w.r.t. one image is that image's own gradient.
    """
    out = []
    for images, _, _ in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        images = images.to(device).requires_grad_(True)
        f2, f3 = encoder(images)
        r2, r3 = model(f2, f3)
        maps = anomaly_map(f2, f3, r2, r3, cfg.img_size, cfg.alpha, cfg.beta)
        image_scores(maps, cfg.k_percent).sum().backward()
        out.append(images.grad.abs().amax(dim=1).cpu())
    return torch.cat(out)


def evaluate(maps: torch.Tensor, labels: np.ndarray, masks: torch.Tensor, val_maps: torch.Tensor,
             cfg: Config, saliency: torch.Tensor | None = None) -> dict:
    scores = image_scores(maps, cfg.k_percent).numpy()
    val_scores = image_scores(val_maps, cfg.k_percent).numpy()
    defect = labels == 1
    gt = masks.numpy()

    threshold = float(np.percentile(val_scores, cfg.val_threshold_percentile))
    pred = scores > threshold

    metrics = {
        "image_auroc": float(roc_auc_score(labels, scores)),
        # Ablation: the original notebook's scoring (top-k of per-image-normalized maps).
        "image_auroc_normalized_maps": float(roc_auc_score(
            labels, image_scores(normalize_per_image(maps), cfg.k_percent).numpy())),
        "pixel_auroc": float(roc_auc_score(gt.ravel(), maps.numpy().ravel())),
        "iou_top_percent_defects": float(np.mean([
            top_percent_iou(m, g, cfg.iou_top_percent) for m, g in zip(maps.numpy()[defect], gt[defect])
        ])),
        "val_threshold": threshold,
        "defect_recall_at_val_threshold": float(pred[defect].mean()),
        "good_false_positive_rate_at_val_threshold": float(pred[~defect].mean()),
    }
    if saliency is not None:
        sal = saliency.numpy()
        metrics["saliency_pixel_auroc"] = float(roc_auc_score(gt.ravel(), sal.ravel()))
        metrics["saliency_iou_top_percent_defects"] = float(np.mean([
            top_percent_iou(s, g, cfg.iou_top_percent) for s, g in zip(sal[defect], gt[defect])
        ]))
    return metrics
