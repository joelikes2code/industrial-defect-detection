"""PatchCore baseline (Roth et al., "Towards Total Recall in Industrial Anomaly Detection", CVPR 2022).

A memory bank of good-image patch features; a test patch's anomaly score is its distance to the nearest
bank patch. Built on EXACTLY the same inputs as the reconstruction method (frozen ResNet18 layer2 +
layer3, same resolution, same train/validation split per seed, same smoothing and threshold rule), so
the comparison isolates "look up normal patches" vs. "learn to reconstruct them".

Deliberate differences from the paper: ResNet18 instead of WideResNet50 (the controlled part); patch
features are the plain concatenation of the two levels (384 dims) instead of an adaptive pool to 1024;
the image score is the max patch distance without the paper's reweighting step.
"""
import torch
import torch.nn.functional as F

from defect_detection.scoring import gaussian_smooth
from defect_detection.train import Features


def patch_embeddings(f2: torch.Tensor, f3: torch.Tensor) -> torch.Tensor:
    """Locally aware patch features: 3x3 neighbourhood average per level, layer3 upsampled to layer2's grid,
    concatenated. [B, 128, h, w] + [B, 256, h/2, w/2] -> [B, h, w, 384]."""
    a2 = F.avg_pool2d(f2, kernel_size=3, stride=1, padding=1)
    a3 = F.avg_pool2d(f3, kernel_size=3, stride=1, padding=1)
    a3 = F.interpolate(a3, size=a2.shape[-2:], mode="bilinear", align_corners=False)
    return torch.cat([a2, a3], dim=1).permute(0, 2, 3, 1)


def greedy_coreset(x: torch.Tensor, n: int, seed: int, proj_dim: int = 128) -> torch.Tensor:
    """Greedy k-center selection of n rows of x [M, C]: each pick is the point farthest from all picks so
    far, so the subset covers the feature space. Distances on a random projection, as in the paper."""
    if n >= len(x):
        return torch.arange(len(x), device=x.device)
    g = torch.Generator().manual_seed(seed)
    z = x
    if proj_dim < x.shape[1]:
        z = x @ (torch.randn(x.shape[1], proj_dim, generator=g) / proj_dim ** 0.5).to(x.device, x.dtype)
    picks = [int(torch.randint(len(x), (1,), generator=g))]
    min_d = ((z - z[picks[0]]) ** 2).sum(1)
    for _ in range(n - 1):
        i = int(torch.argmax(min_d))
        picks.append(i)
        min_d = torch.minimum(min_d, ((z - z[i]) ** 2).sum(1))
    return torch.tensor(picks, device=x.device)


class PatchCore:
    def __init__(self, coreset_ratio: float, seed: int, device: torch.device):
        self.coreset_ratio, self.seed, self.device = coreset_ratio, seed, device
        self.bank: torch.Tensor | None = None

    @torch.no_grad()
    def fit(self, feats: Features, batch_size: int = 32) -> "PatchCore":
        emb = torch.cat([patch_embeddings(feats.f2[i:i + batch_size].to(self.device),
                                          feats.f3[i:i + batch_size].to(self.device)).flatten(0, 2)
                         for i in range(0, len(feats), batch_size)])
        n = max(1, int(len(emb) * self.coreset_ratio))
        self.bank = emb[greedy_coreset(emb, n, self.seed)]
        return self

    @torch.no_grad()
    def patch_scores(self, feats: Features, batch_size: int = 8, chunk: int = 4096) -> torch.Tensor:
        """Distance of every patch to its nearest bank patch: [N, h, w] on CPU."""
        if self.bank is None:
            raise RuntimeError("call fit() first")
        out = []
        for i in range(0, len(feats), batch_size):
            emb = patch_embeddings(feats.f2[i:i + batch_size].to(self.device),
                                   feats.f3[i:i + batch_size].to(self.device))
            b, h, w, c = emb.shape
            q = emb.reshape(-1, c)
            d = torch.cat([torch.cdist(q[j:j + chunk], self.bank).min(dim=1).values for j in range(0, len(q), chunk)])
            out.append(d.view(b, h, w).cpu())
        return torch.cat(out)

    @staticmethod
    def maps_and_scores(patch: torch.Tensor, img_size: int, sigma: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Pixel map (upsampled, Gaussian-smoothed) and image score (max patch distance)."""
        up = F.interpolate(patch.unsqueeze(1), size=(img_size, img_size), mode="bilinear", align_corners=False)
        return gaussian_smooth(up.squeeze(1), sigma), patch.flatten(1).amax(dim=1)
