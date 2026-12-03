"""Figures for the README / notebook."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from defect_detection.data import MVTecCategory, denormalize  # noqa: E402
from defect_detection.scoring import normalize_per_image  # noqa: E402


def plot_examples(dataset: MVTecCategory, indices: list[int], maps: torch.Tensor, saliency: torch.Tensor | None,
                  scores: np.ndarray, threshold: float, path: Path,
                  map_title: str = "Feature-reconstruction error") -> None:
    """One row per image: original | anomaly heatmap | gradient saliency (if given) | ground-truth mask."""
    heat = normalize_per_image(maps[indices]).numpy()  # display only
    sal = normalize_per_image(saliency[indices]).numpy() if saliency is not None else None
    cols = 4 if sal is not None else 3
    fig, axes = plt.subplots(len(indices), cols, figsize=(3 * cols, 3 * len(indices)), squeeze=False)
    for row, idx in enumerate(indices):
        image, label, mask = dataset[idx]
        img = denormalize(image)
        verdict = "flagged" if scores[idx] > threshold else "passed"
        axes[row, 0].imshow(img)
        axes[row, 0].set_title(f"{dataset.samples[idx][1]} | score {scores[idx]:.3f} ({verdict})", fontsize=9)
        axes[row, 1].imshow(img)
        axes[row, 1].imshow(heat[row], cmap="jet", alpha=0.5)
        axes[row, 1].set_title(map_title, fontsize=9)
        if sal is not None:
            axes[row, 2].imshow(img)
            axes[row, 2].imshow(sal[row], cmap="hot", alpha=0.5)
            axes[row, 2].set_title("Gradient saliency", fontsize=9)
        axes[row, -1].imshow(mask.numpy(), cmap="gray")
        axes[row, -1].set_title("Ground-truth mask", fontsize=9)
        for ax in axes[row]:
            ax.axis("off")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_roc(labels: np.ndarray, scores_by_seed: dict[int, np.ndarray], aucs: dict[int, float], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.5, 4))
    for seed, scores in scores_by_seed.items():
        fpr, tpr, _ = roc_curve(labels, scores)
        ax.plot(fpr, tpr, alpha=0.8, label=f"seed {seed} (AUROC {aucs[seed]:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Image-level ROC (test set)")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
