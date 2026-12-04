"""Feature extraction (once) and decoder training with early stopping.

The encoder is frozen and there is no augmentation, so every image's features are identical in every
epoch and every seed: extracting them once and training the decoders on cached tensors gives the same
result as re-running the encoder each step, at a fraction of the cost (this is what makes multi-seed
runs feasible on a CPU).
"""
import copy
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from defect_detection.config import Config
from defect_detection.model import FeatureReconstructor, FrozenResNet18Features


@dataclass
class Features:
    f2: torch.Tensor
    f3: torch.Tensor

    def __len__(self) -> int:
        return len(self.f2)

    def subset(self, idx: torch.Tensor) -> "Features":
        return Features(self.f2[idx], self.f3[idx])


@dataclass
class TrainResult:
    model: FeatureReconstructor
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    best_epoch: int = 0
    best_val_loss: float = float("inf")


@torch.no_grad()
def extract_features(encoder: FrozenResNet18Features, dataset: Dataset, device: torch.device,
                     batch_size: int = 32) -> Features:
    f2s, f3s = [], []
    for images, _, _ in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        f2, f3 = encoder(images.to(device))
        f2s.append(f2.cpu())
        f3s.append(f3.cpu())
    return Features(torch.cat(f2s), torch.cat(f3s))


def split_indices(n: int, val_split: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    n_val = int(n * val_split)
    return perm[n_val:], perm[:n_val]


HOLDOUTS = ("shared", "split")


def split_holdout(val_idx: torch.Tensor, holdout: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Held-out indices -> (early-stopping indices, calibration indices) for cfg.holdout. val_idx is already a
    random permutation (split_indices), so taking halves in order is a random split."""
    if holdout == "shared":
        return val_idx, val_idx
    if holdout != "split":
        raise ValueError(f"unknown holdout {holdout!r}; expected one of {HOLDOUTS}")
    if len(val_idx) < 2:
        raise ValueError(f"holdout='split' needs at least 2 held-out images, got {len(val_idx)}; raise val_split")
    n_stop = len(val_idx) // 2
    return val_idx[:n_stop], val_idx[n_stop:]


def _reconstruction_loss(model: FeatureReconstructor, feats: Features) -> torch.Tensor:
    r2, r3 = model(feats.f2, feats.f3)
    return F.mse_loss(r2, feats.f2) + F.mse_loss(r3, feats.f3)


def train_decoders(train: Features, val: Features, cfg: Config, seed: int, device: torch.device) -> TrainResult:
    """Train on good-image features; keep the weights from the best validation epoch."""
    torch.manual_seed(seed)
    model = FeatureReconstructor().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    shuffle = torch.Generator().manual_seed(seed)
    result = TrainResult(model=model)
    best_state, stale, patience_ref = None, 0, float("inf")
    val_dev = Features(val.f2.to(device), val.f3.to(device))

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total, n_batches = 0.0, 0
        for batch in torch.randperm(len(train), generator=shuffle).split(cfg.batch_size):
            loss = _reconstruction_loss(model, Features(train.f2[batch].to(device), train.f3[batch].to(device)))
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}; lower the learning rate.")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total, n_batches = total + loss.item(), n_batches + 1
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_loss = _reconstruction_loss(model, val_dev).item()
        result.train_loss.append(total / n_batches)
        result.val_loss.append(val_loss)

        if val_loss < result.best_val_loss:  # always keep the best weights, however small the gain
            result.best_val_loss, result.best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
        if val_loss < patience_ref * (1 - cfg.early_stop_min_delta):  # only a real gain resets patience
            patience_ref, stale = val_loss, 0
        else:
            stale += 1
            if stale >= cfg.early_stop_patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return result
