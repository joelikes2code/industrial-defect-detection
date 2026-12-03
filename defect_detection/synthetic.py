"""CutPaste synthetic defects (Li et al., CVPR 2021) for label-free model selection.

The validation split holds only good images, so on its own it cannot tell which scoring method detects
defects best. Pasting a brightness-jittered rectangle cut from the same image elsewhere gives each
validation image a "defective" twin with a known mask. Methods are then compared on good-vs-synthetic
validation images; no real defect and no test image is involved.

Whether CutPaste is a good stand-in for real defects is itself an empirical question: the benchmark
reports both the synthetic validation AUROC and the real test AUROC so the two can be compared.
"""
import numpy as np
import torch
from torch.utils.data import Dataset

from defect_detection.data import IMAGENET_MEAN, IMAGENET_STD, MVTecCategory

_MEAN = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
_STD = torch.tensor(IMAGENET_STD).view(3, 1, 1)


class CutPasteSet(Dataset):
    """One synthetic defect per base image in `indices`; items are (image, 1, mask) like MVTecCategory.
    Patch geometry and jitter are drawn once from `seed`, so the set is identical on every access."""

    def __init__(self, base: MVTecCategory, indices: list[int], seed: int,
                 area: tuple[float, float] = (0.02, 0.15), aspect: tuple[float, float] = (0.3, 3.3),
                 brightness: tuple[float, float] = (0.85, 1.15)):
        self.base, self.indices = base, list(indices)
        rng = np.random.default_rng(seed)
        size = base.img_size
        self.params = []
        for _ in self.indices:
            a = rng.uniform(*area) * size * size
            r = np.exp(rng.uniform(np.log(aspect[0]), np.log(aspect[1])))
            h = int(np.clip(round(np.sqrt(a * r)), 2, size - 1))
            w = int(np.clip(round(np.sqrt(a / r)), 2, size - 1))
            src = (int(rng.integers(0, size - h + 1)), int(rng.integers(0, size - w + 1)))
            dst = (int(rng.integers(0, size - h + 1)), int(rng.integers(0, size - w + 1)))
            jitter = torch.tensor(rng.uniform(*brightness, size=3), dtype=torch.float32).view(3, 1, 1)
            self.params.append((h, w, src, dst, jitter))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        image, _, _ = self.base[self.indices[i]]
        h, w, (sy, sx), (dy, dx), jitter = self.params[i]
        pixels = image * _STD + _MEAN  # back to [0, 1], where brightness jitter means something
        out = pixels.clone()
        out[:, dy:dy + h, dx:dx + w] = (pixels[:, sy:sy + h, sx:sx + w] * jitter).clamp(0, 1)
        mask = torch.zeros(image.shape[1:], dtype=torch.uint8)
        mask[dy:dy + h, dx:dx + w] = 1
        return (out - _MEAN) / _STD, 1, mask
