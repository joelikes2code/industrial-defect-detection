"""MVTec AD loading with labels and masks derived from folder NAMES.

torchvision's ImageFolder numbers classes alphabetically, so in a test folder holding
`broken_large, broken_small, contamination, good` the good class is index 3, not 0 -- and the train
folder (only `good`) maps `good` to 0. Mixing the two silently inverts the labels. This loader never
uses class indices: label = 0 if the image's folder is `good`, else 1.
"""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

GOOD = "good"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def image_transform(img_size: int) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def denormalize(image: torch.Tensor) -> np.ndarray:
    """[3,H,W] normalized tensor -> [H,W,3] float array in [0, 1] for display."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (image.detach().cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


class MVTecCategory(Dataset):
    """One MVTec AD category split. Items are (image [3,H,W], label 0/1, mask [H,W] uint8).

    `samples` lists (path, defect_type) in a deterministic order (folder, then file name).
    """

    def __init__(self, data_root: str | Path, category: str, split: str, img_size: int = 128):
        self.root = Path(data_root) / category
        split_dir = self.root / split
        if not split_dir.is_dir():
            raise FileNotFoundError(
                f"Expected an MVTec AD split folder at {split_dir}. "
                f"Check data_root ({data_root}) and category ({category})."
            )
        self.img_size = img_size
        self.transform = image_transform(img_size)
        self.samples = [
            (path, defect_dir.name)
            for defect_dir in sorted(p for p in split_dir.iterdir() if p.is_dir())
            for path in sorted(defect_dir.glob("*.png"))
        ]
        if not self.samples:
            raise FileNotFoundError(f"No .png images found under {split_dir}.")

    @staticmethod
    def label_for(defect_type: str) -> int:
        return 0 if defect_type == GOOD else 1

    @property
    def labels(self) -> np.ndarray:
        return np.array([self.label_for(t) for _, t in self.samples])

    def load_mask(self, path: Path, defect_type: str) -> torch.Tensor:
        if defect_type == GOOD:
            return torch.zeros(self.img_size, self.img_size, dtype=torch.uint8)
        mask_path = self.root / "ground_truth" / defect_type / f"{path.stem}_mask.png"
        if not mask_path.exists():
            raise FileNotFoundError(f"Ground-truth mask missing for {path}: expected {mask_path}")
        mask = Image.open(mask_path).convert("L").resize((self.img_size, self.img_size), Image.NEAREST)
        return torch.from_numpy((np.array(mask) > 127).astype(np.uint8))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, defect_type = self.samples[idx]
        image = self.transform(Image.open(path).convert("RGB"))
        return image, self.label_for(defect_type), self.load_mask(path, defect_type)
