"""Unit tests on a tiny synthetic MVTec-style folder: no dataset download, no pretrained weights."""
import numpy as np
import pytest
import torch
from PIL import Image

from defect_detection.config import Config
from defect_detection.data import MVTecCategory
from defect_detection.evaluate import compute_maps, evaluate
from defect_detection.model import FeatureReconstructor, FrozenResNet18Features
from defect_detection.scoring import anomaly_map, image_scores, normalize_per_image, top_percent_iou
from defect_detection.train import extract_features, split_indices, train_decoders

SIZE = 64


def _png(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((80, 80, 3), value, dtype=np.uint8)).save(path)


def _mask(path, box):
    path.parent.mkdir(parents=True, exist_ok=True)
    m = np.zeros((80, 80), dtype=np.uint8)
    m[box] = 255
    Image.fromarray(m).save(path)


@pytest.fixture
def mvtec_root(tmp_path):
    """Defect folders sort BOTH before ('broken') and after ('zz_scratch') 'good', as in real MVTec
    categories, so any code that assumes class index 0 == good gets the wrong answer."""
    cat = tmp_path / "widget"
    for i in range(6):
        _png(cat / "train" / "good" / f"{i:03d}.png", 100)
    for i in range(2):
        _png(cat / "test" / "good" / f"{i:03d}.png", 100)
    for defect in ("broken", "zz_scratch"):
        for i in range(2):
            _png(cat / "test" / defect / f"{i:03d}.png", 200)
            _mask(cat / "ground_truth" / defect / f"{i:03d}_mask.png", (slice(0, 40), slice(0, 40)))
    return tmp_path


def test_labels_come_from_folder_names_not_class_indices(mvtec_root):
    test = MVTecCategory(mvtec_root, "widget", "test", SIZE)
    types = [t for _, t in test.samples]
    assert types == ["broken", "broken", "good", "good", "zz_scratch", "zz_scratch"]
    assert test.labels.tolist() == [1, 1, 0, 0, 1, 1]


def test_masks_zero_for_good_and_binary_for_defects(mvtec_root):
    test = MVTecCategory(mvtec_root, "widget", "test", SIZE)
    _, label_good, mask_good = test[2]
    _, label_bad, mask_bad = test[0]
    assert label_good == 0 and mask_good.sum() == 0
    assert label_bad == 1 and set(mask_bad.unique().tolist()) == {0, 1}
    assert mask_bad.float().mean() == pytest.approx(0.25, abs=0.02)  # 40x40 of 80x80


def test_missing_mask_raises(mvtec_root):
    (mvtec_root / "widget" / "ground_truth" / "broken" / "000_mask.png").unlink()
    test = MVTecCategory(mvtec_root, "widget", "test", SIZE)
    with pytest.raises(FileNotFoundError, match="mask missing"):
        test[0]


def test_missing_split_folder_names_path(tmp_path):
    with pytest.raises(FileNotFoundError, match="widget"):
        MVTecCategory(tmp_path, "widget", "test", SIZE)


def test_image_score_uses_raw_magnitude():
    """A map that is uniformly 10x larger must score 10x higher; after per-image normalization the
    two become indistinguishable -- the bug the raw scoring fixes."""
    base = torch.rand(1, 32, 32)
    maps = torch.cat([base, 10 * base])
    raw = image_scores(maps, k_percent=1.0)
    assert raw[1] == pytest.approx(10 * raw[0])
    normed = image_scores(normalize_per_image(maps), k_percent=1.0)
    assert normed[0] == pytest.approx(normed[1].item(), abs=1e-5)


def test_image_score_is_top_k_mean():
    maps = torch.arange(100, dtype=torch.float32).view(1, 10, 10)
    assert image_scores(maps, k_percent=5.0).item() == pytest.approx(np.mean([95, 96, 97, 98, 99]))


def test_anomaly_map_zero_for_perfect_reconstruction_and_upsampled():
    f2, f3 = torch.rand(2, 128, 8, 8), torch.rand(2, 256, 4, 4)
    maps = anomaly_map(f2, f3, f2.clone(), f3.clone(), out_size=SIZE, alpha=0.2, beta=0.8)
    assert maps.shape == (2, SIZE, SIZE) and torch.all(maps == 0)


def test_top_percent_iou():
    score = np.zeros((10, 10))
    score[:2, :5] = 1.0  # top 10% of pixels
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[:2, :5] = 1
    assert top_percent_iou(score, mask, top_percent=10) == pytest.approx(1.0)
    assert top_percent_iou(score, np.zeros_like(mask), top_percent=10) == 0.0


def test_encoder_is_frozen_and_stays_in_eval():
    enc = FrozenResNet18Features(pretrained=False)
    enc.train()
    assert not enc.training and not any(p.requires_grad for p in enc.parameters())
    f2, f3 = enc(torch.rand(2, 3, 128, 128))
    assert f2.shape == (2, 128, 16, 16) and f3.shape == (2, 256, 8, 8)


def test_split_is_disjoint_and_seeded():
    tr, va = split_indices(50, 0.2, seed=3)
    assert len(va) == 10 and len(tr) == 40 and not set(tr.tolist()) & set(va.tolist())
    assert torch.equal(va, split_indices(50, 0.2, seed=3)[1])


def test_end_to_end_on_synthetic_data_separates_defects(mvtec_root):
    """Train on uniform grey 'good' images; brighter test images must score higher."""
    cfg = Config(img_size=SIZE, epochs=15, batch_size=4, early_stop_patience=15)
    device = torch.device("cpu")
    torch.manual_seed(0)
    enc = FrozenResNet18Features(pretrained=False)
    train = MVTecCategory(mvtec_root, "widget", "train", SIZE)
    test = MVTecCategory(mvtec_root, "widget", "test", SIZE)
    feats, test_feats = extract_features(enc, train, device), extract_features(enc, test, device)
    tr, va = split_indices(len(feats), 0.34, seed=0)
    result = train_decoders(feats.subset(tr), feats.subset(va), cfg, seed=0, device=device)
    assert isinstance(result.model, FeatureReconstructor) and 1 <= result.best_epoch <= cfg.epochs

    masks = torch.stack([test[i][2] for i in range(len(test))])
    metrics = evaluate(compute_maps(result.model, test_feats, cfg, device), test.labels, masks,
                       compute_maps(result.model, feats.subset(va), cfg, device), cfg)
    assert metrics["image_auroc"] == pytest.approx(1.0)
