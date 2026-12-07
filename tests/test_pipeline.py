"""Unit tests on a tiny synthetic MVTec-style folder: no dataset download, no pretrained weights."""
import numpy as np
import pytest
import torch
from PIL import Image

from defect_detection.config import Config
from defect_detection.data import MVTecCategory
from defect_detection.evaluate import (aupro, bootstrap_auroc_ci, compute_level_maps, evaluate, headline_metrics,
                                       level_stats)
from defect_detection.model import FeatureReconstructor, FrozenResNet18Features
from defect_detection.patchcore import PatchCore, greedy_coreset
from defect_detection.run import run_category
from defect_detection.synthetic import CutPasteSet
from defect_detection.scoring import (SCORE_METHODS, LevelStats, anomaly_map, gaussian_smooth, image_scores,
                                      method_map, normalize_per_image, standardized_map, top_percent_iou)
from defect_detection.train import extract_features, split_holdout, split_indices, train_decoders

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


def test_split_holdout_shared_reuses_and_split_halves_disjointly():
    _, va = split_indices(50, 0.2, seed=3)
    stop, cal = split_holdout(va, "shared")
    assert torch.equal(stop, va) and torch.equal(cal, va)
    stop, cal = split_holdout(va, "split")
    assert len(stop) == 5 and len(cal) == 5 and set(stop.tolist()) | set(cal.tolist()) == set(va.tolist())
    assert not set(stop.tolist()) & set(cal.tolist())
    with pytest.raises(ValueError):
        split_holdout(va[:1], "split")
    with pytest.raises(ValueError):
        split_holdout(va, "nope")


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
    stats = level_stats(result.model, feats.subset(tr), cfg, device)
    metrics = evaluate(compute_level_maps(result.model, test_feats, cfg, device),
                       compute_level_maps(result.model, feats.subset(va), cfg, device), stats, test.labels, masks, cfg)
    for method in SCORE_METHODS:
        assert metrics[f"image_auroc_{method}"] == pytest.approx(1.0), method
    assert metrics["image_auroc"] == metrics[f"image_auroc_{cfg.score_method}"]


def test_gaussian_smooth_keeps_constants_and_spreads_spikes():
    flat = torch.full((1, 32, 32), 3.0)
    assert torch.allclose(gaussian_smooth(flat, sigma=2.0), flat)
    spike = torch.zeros(1, 32, 32)
    spike[0, 16, 16] = 1.0
    smooth = gaussian_smooth(spike, sigma=2.0)
    assert smooth.shape == spike.shape and smooth.max() < 0.1
    assert smooth.sum().item() == pytest.approx(1.0, abs=1e-4)  # mass is kept away from the borders
    assert smooth.argmax().item() == spike.argmax().item()


def test_smoothmax_ignores_an_isolated_hot_pixel_more_than_a_hot_region():
    """The point of smoothing: one noisy pixel should outscore a real (spatially coherent) defect less."""
    noise, region = torch.zeros(1, 32, 32), torch.zeros(1, 32, 32)
    noise[0, 10, 10] = 1.0
    region[0, 8:14, 8:14] = 0.5
    assert noise.amax() > region.amax()
    assert gaussian_smooth(noise, 2.0).amax() < gaussian_smooth(region, 2.0).amax()


def test_standardized_map_removes_level_scale():
    """Scaling one level's errors by 100x must not change the standardized map."""
    e2, e3 = torch.rand(2, 8, 8), torch.rand(2, 8, 8)
    stats = LevelStats(e2.mean().item(), e2.std().item(), e3.mean().item(), e3.std().item())
    big = LevelStats(stats.mean2, stats.std2, 100 * stats.mean3, 100 * stats.std3)
    assert torch.allclose(standardized_map(e2, e3, stats), standardized_map(e2, 100 * e3, big), atol=1e-5)


def test_method_map_rejects_unknown_method():
    with pytest.raises(ValueError, match="unknown score method"):
        method_map(torch.rand(1, 8, 8), torch.rand(1, 8, 8), "max", LevelStats(0, 1, 0, 1), 0.2, 0.8, 1.0)


def test_early_stopping_needs_a_real_improvement(mvtec_root):
    """A large min_delta must stop training well before the epoch cap, yet keep the best weights."""
    cfg = Config(img_size=SIZE, epochs=60, batch_size=4, early_stop_patience=2, early_stop_min_delta=0.5)
    device = torch.device("cpu")
    enc = FrozenResNet18Features(pretrained=False)
    feats = extract_features(enc, MVTecCategory(mvtec_root, "widget", "train", SIZE), device)
    tr, va = split_indices(len(feats), 0.34, seed=0)
    result = train_decoders(feats.subset(tr), feats.subset(va), cfg, seed=0, device=device)
    assert len(result.val_loss) < cfg.epochs
    assert result.best_val_loss == min(result.val_loss)


def test_greedy_coreset_covers_every_cluster():
    """k-center must take one point from each of three far-apart clusters before any second point."""
    torch.manual_seed(0)
    centers = torch.tensor([[0.0, 0.0], [100.0, 0.0], [0.0, 100.0]])
    x = torch.cat([c + torch.randn(50, 2) for c in centers])
    picks = greedy_coreset(x, 3, seed=0, proj_dim=128)  # proj_dim > C: no projection
    assert len(set(picks.tolist())) == 3
    assert {int(p) // 50 for p in picks} == {0, 1, 2}


def test_patchcore_full_bank_scores_training_images_zero(mvtec_root):
    enc = FrozenResNet18Features(pretrained=False)
    feats = extract_features(enc, MVTecCategory(mvtec_root, "widget", "train", SIZE), torch.device("cpu"))
    pc = PatchCore(coreset_ratio=1.0, seed=0, device=torch.device("cpu")).fit(feats)
    # Every training patch is in the bank, so its distance is 0 up to float error: torch.cdist uses
    # ||a||^2 + ||b||^2 - 2ab, and the sqrt turns ~1e-6 of cancellation into ~1e-3.
    typical = torch.cdist(pc.bank[:200], pc.bank[200:400]).median()
    assert pc.patch_scores(feats).max() < 1e-2 * typical


def test_patchcore_end_to_end_separates_defects(mvtec_root):
    cfg = Config(img_size=SIZE)
    device = torch.device("cpu")
    enc = FrozenResNet18Features(pretrained=False)
    train = MVTecCategory(mvtec_root, "widget", "train", SIZE)
    test = MVTecCategory(mvtec_root, "widget", "test", SIZE)
    feats, test_feats = extract_features(enc, train, device), extract_features(enc, test, device)
    tr, va = split_indices(len(feats), 0.34, seed=0)
    pc = PatchCore(0.1, seed=0, device=device).fit(feats.subset(tr))
    maps, scores = PatchCore.maps_and_scores(pc.patch_scores(test_feats), SIZE, cfg.smooth_sigma)
    _, val_scores = PatchCore.maps_and_scores(pc.patch_scores(feats.subset(va)), SIZE, cfg.smooth_sigma)
    masks = torch.stack([test[i][2] for i in range(len(test))])
    metrics = headline_metrics(maps, scores.numpy(), val_scores.numpy(), test.labels, masks, cfg)
    assert maps.shape == (len(test), SIZE, SIZE)
    assert metrics["image_auroc"] == pytest.approx(1.0)


def _two_region_masks():
    """Two images: one with a 4-pixel defect, one with a 400-pixel defect."""
    masks = np.zeros((2, 64, 64), dtype=np.uint8)
    masks[0, 10:12, 10:12] = 1
    masks[1, 20:40, 20:40] = 1
    return masks


def test_aupro_perfect_and_random_maps():
    masks = _two_region_masks()
    assert aupro(masks.astype(float), masks) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    big = np.zeros((40, 64, 64), dtype=np.uint8)
    big[:, 5:25, 5:25] = 1
    # A random map finds each region in proportion to the FPR: PRO(t) ~ FPR, area/0.3 ~ 0.15.
    assert aupro(rng.random(big.shape), big) == pytest.approx(0.15, abs=0.01)


def test_aupro_weights_regions_equally_whatever_their_size():
    """Find only the TINY defect perfectly: pixel-level recall would be ~1%, but it is half the regions.
    Everything else is random, so PRO(f) = 0.5 + 0.5 f and the normalized area is 0.575."""
    masks = _two_region_masks()
    maps = np.random.default_rng(0).random(masks.shape)
    maps[0][masks[0] == 1] = 2.0
    assert aupro(maps, masks) == pytest.approx(0.575, abs=0.02)


def test_cutpaste_changes_only_the_masked_patch_and_is_deterministic(mvtec_root):
    # Pixels outside the pasted rectangle must be untouched (up to the normalize/denormalize round trip).
    base = MVTecCategory(mvtec_root, "widget", "test", SIZE)
    synth = CutPasteSet(base, [0, 2], seed=0)
    image, label, mask = synth[1]
    original = base[2][0]
    assert label == 1 and mask.dtype == torch.uint8 and 0.02 * SIZE ** 2 * 0.5 <= mask.sum() <= 0.15 * SIZE ** 2 * 1.5
    assert torch.allclose(image[:, mask == 0], original[:, mask == 0], atol=1e-5)
    assert torch.equal(synth[1][0], CutPasteSet(base, [0, 2], seed=0)[1][0])
    assert not torch.equal(synth[1][2], CutPasteSet(base, [0, 2], seed=1)[1][2])


def test_bootstrap_ci_brackets_the_estimate():
    rng = np.random.default_rng(0)
    labels = np.r_[np.ones(40), np.zeros(20)].astype(int)
    scores = labels + rng.normal(0, 0.8, len(labels))
    lo, hi = bootstrap_auroc_ci(labels, scores, n_boot=300)
    from sklearn.metrics import roc_auc_score
    assert lo < roc_auc_score(labels, scores) < hi and hi - lo < 0.4
    assert bootstrap_auroc_ci(labels, labels.astype(float), n_boot=50) == (1.0, 1.0)


def test_pair_matrix_mean_is_sklearn_auroc_including_ties():
    from sklearn.metrics import roc_auc_score
    from defect_detection.compare import pair_matrix
    rng = np.random.default_rng(0)
    labels = np.r_[np.ones(30), np.zeros(20)].astype(int)
    scores = rng.integers(0, 6, size=(3, 50)).astype(float)  # few distinct values: many ties
    expected = np.mean([roc_auc_score(labels, s) for s in scores])
    assert pair_matrix(labels, scores).mean() == pytest.approx(expected)


def test_paired_bootstrap_is_zero_for_identical_methods_and_tighter_than_unpaired():
    from defect_detection.compare import bootstrap_difference, interval
    rng = np.random.default_rng(1)
    labels = np.r_[np.ones(40), np.zeros(25)].astype(int)
    a = labels + rng.normal(0, 0.8, size=(2, 65))
    same = bootstrap_difference(labels, a, a, n_boot=500)
    assert np.all(same["paired_samples"] == 0) and same["diff"] == 0
    b = a + rng.normal(0, 0.3, size=a.shape)  # a correlated second method, like two methods on the same images
    r = bootstrap_difference(labels, a, b, n_boot=2000)
    (pl, ph), (ul, uh) = interval(r["paired_samples"]), interval(r["unpaired_samples"])
    assert pl <= r["diff"] <= ph and ph - pl < uh - ul


def test_selection_records_hits_regret_and_ties():
    from defect_detection.selection import seed_records, summarize
    methods = ("raw_topk", "raw_smoothmax", "std_topk", "std_smoothmax")

    def seed(test, synth):
        return {**{f"image_auroc_{m}": v for m, v in zip(methods, test, strict=True)},
                **{f"synthetic_val_auroc_{m}": v for m, v in zip(methods, synth, strict=True)}}

    metrics = {"config": {"score_method": "std_smoothmax"},
               "per_seed": {"0": seed([0.90, 0.80, 0.95, 0.85], [0.7, 0.6, 0.9, 0.8]),   # picks the test-best
                            "1": seed([0.90, 0.90, 0.80, 0.70], [1.0, 1.0, 0.9, 0.9])},  # tied, tie-break picks
               "training": {"0": {"selected_method": "std_topk"}, "1": {"selected_method": "raw_topk"}}}
    r0, r1 = seed_records(metrics)
    assert r0["hit"] and r0["regret"] == 0 and r0["regret_default"] == pytest.approx(0.10) and not r0["tie"]
    assert r1["hit"] and r1["test_best"] == ["raw_topk", "raw_smoothmax"] and r1["chance_hit"] == 0.5
    assert r1["tie"] and r1["spread"] == pytest.approx(0.20)
    metrics["training"]["0"]["selected_method"] = "raw_smoothmax"
    s = summarize(seed_records(metrics))
    assert s["hits"] == 1 and s["mean_regret"] == pytest.approx(0.075) and s["tie_decided"] == 1


def test_conformal_threshold_is_the_right_order_statistic_and_controls_false_positives():
    from defect_detection.evaluate import calibrated_threshold
    cfg = Config()
    s = np.arange(1, 40, dtype=float)  # n = 39: rank ceil(40 * 0.95) = 38
    assert calibrated_threshold(s, cfg, "conformal") == 38.0
    assert calibrated_threshold(s, cfg, "percentile") < 38.0  # the plain percentile sits lower
    assert calibrated_threshold(np.arange(10.0), cfg, "conformal") == 9.0  # n < 19: the largest score
    with pytest.raises(ValueError):
        calibrated_threshold(s, cfg, "nope")
    # Exchangeable scores: the share of new good images above the threshold averages <= 5% for small n.
    rng = np.random.default_rng(0)
    fpr = {rule: np.mean([(rng.normal(size=2000) > calibrated_threshold(rng.normal(size=20), cfg, rule)).mean()
                          for _ in range(2000)]) for rule in ("conformal", "percentile")}
    assert fpr["conformal"] <= 0.05 < fpr["percentile"]


@pytest.mark.parametrize("method,holdout", [("reconstruction", "shared"), ("patchcore", "shared"),
                                            ("reconstruction", "split")])
def test_run_category_writes_complete_metrics(mvtec_root, tmp_path, method, holdout):
    import json
    cfg = Config(data_root=str(mvtec_root), category="widget", img_size=SIZE, epochs=3, batch_size=4,
                 val_split=0.4, holdout=holdout)
    enc = FrozenResNet18Features(pretrained=False)
    summary = run_category(cfg, [0, 1], tmp_path / "out", encoder=enc, method=method)
    saved = json.loads((tmp_path / "out" / "metrics.json").read_text())
    assert saved["method"] == method and set(saved["per_seed"]) == {"0", "1"}
    for key in ("image_auroc", "image_auroc_ci95_low", "pixel_auroc", "aupro_30", "val_threshold"):
        assert key in summary
    assert len(saved["test_images"]["scores"]["0"]) == len(saved["test_images"]["label"])
    assert len(saved["calibration_scores"]["0"]) == saved["training"]["0"]["n_calibration"]
    assert {"val_threshold_conformal", "good_false_positive_rate_at_val_threshold_percentile"} <= set(summary)
    assert summary["val_threshold"] == summary["val_threshold_conformal"]
    assert (tmp_path / "out" / "roc.png").exists() and (tmp_path / "out" / "examples.png").exists()
    if method == "reconstruction":
        assert "image_auroc_val_selected" in summary and "saliency_aupro_30" in summary
        assert saved["training"]["0"]["selected_method"] in SCORE_METHODS
        t = saved["training"]["0"]
        assert (t["n_early_stopping"], t["n_calibration"]) == ((1, 1) if holdout == "split" else (2, 2))


def test_demo_checkpoint_round_trip_and_analysis(mvtec_root, tmp_path):
    """The demo's core (no Gradio needed): train once, reload from the checkpoint, analyze an image."""
    from demo.app import analyze, load_or_train
    cfg = Config(data_root=str(mvtec_root), category="widget", img_size=SIZE, epochs=3, batch_size=4)
    device, enc = torch.device("cpu"), FrozenResNet18Features(pretrained=False)
    model, stats, thr = load_or_train(cfg, 0, enc, device, ckpt_dir=tmp_path)
    assert (tmp_path / f"widget_{SIZE}px_3ep_conformal_seed0.pt").exists()
    _, stats2, thr2 = load_or_train(cfg, 0, enc, device, ckpt_dir=tmp_path)
    assert (stats2, thr2) == (stats, thr)
    image = Image.open(next((mvtec_root / "widget" / "test" / "broken").glob("*.png")))
    overlay, score, defect = analyze(image, enc, model, stats, thr, cfg, device)
    assert overlay.size == image.size and isinstance(score, float) and defect == (score > thr)


def test_shift_analysis_separates_bulk_shift_from_exchangeable_scores():
    from defect_detection.shift import analyze_category
    cfg, rng = Config(), np.random.default_rng(0)

    def metrics(offset):
        cal = {str(s): rng.normal(size=50).tolist() for s in range(3)}
        labels = [0] * 30 + [1] * 20
        scores = {s: np.r_[rng.normal(offset, 1, 30), rng.normal(4, 1, 20)].tolist() for s in cal}
        return {"calibration_scores": cal, "test_images": {"label": labels, "scores": scores}}

    same = analyze_category(metrics(0.0), cfg, rng)
    shifted = analyze_category(metrics(2.0), cfg, rng)
    assert 0.35 < same["mean_shift_auc"] < 0.65 and same["verdict"] in ("ok", "noise")
    assert shifted["mean_shift_auc"] > 0.8 and shifted["verdict"] == "shift"
    assert shifted["median_fpr_p"] < 0.05 and shifted["flagged_good_images"]
    assert shifted["mean_fpr_recalibrated"] < shifted["mean_fpr"]  # good test images in calibration help
    assert same["expected_fpr"] == pytest.approx(2 / 51)  # n = 50: rank ceil(51 * 0.95) = 49
