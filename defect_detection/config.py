from dataclasses import dataclass


@dataclass
class Config:
    data_root: str = "data/mvtec_anomaly_detection"
    category: str = "bottle"  # any MVTec AD category folder name

    img_size: int = 128
    # An upper bound: early stopping on validation loss decides. With a cap of 20 every run ended at the
    # cap, partly because the cosine schedule drives the LR to zero exactly at the last epoch. 100 was still too
    # short: on grid/screw/capsule a 200-epoch schedule cut the best validation loss by a further 28-39% and raised
    # image AUROC on screw and capsule (results/epochs200), so 200 is the default from that experiment on.
    epochs: int = 200
    batch_size: int = 16
    lr: float = 1e-3
    val_split: float = 0.2  # share of the (all-good) train set held out (see `holdout`)
    # How the held-out good images are used. "shared" (the published results): the same images pick the best
    # epoch AND set the decision threshold and the CutPaste score selection. Picking the epoch with the lowest
    # loss on them could bias their anomaly scores low, and so the threshold too low. "split": a random half picks
    # the epoch, the other half (never seen by training or early stopping) sets the threshold and the selection.
    # The training images are the same either way, so comparing the two isolates the bias; the price is half as
    # many images behind each decision. Measured in results/holdout_split: no measurable bias, while halving the
    # images loosened the threshold, so "shared" stays the default.
    holdout: str = "shared"
    early_stop_patience: int = 6
    # Patience resets only on a relative val-loss improvement larger than this. Otherwise the vanishing
    # improvements of a decaying LR keep every run going to the cap. The best weights are still kept.
    early_stop_min_delta: float = 1e-3

    # Image score / anomaly map method, one of scoring.SCORE_METHODS. "std_smoothmax" was fixed as the
    # default BEFORE its full-benchmark results were seen (literature practice, no test-set selection);
    # all four methods are always reported, the others as ablations.
    score_method: str = "std_smoothmax"

    # Layer2 / layer3 weights for the "raw_*" methods. layer3 (deeper, more semantic) catches structural
    # defects; layer2 adds finer texture detail. 0.2/0.8 is the original notebook's choice, made on bottle.
    alpha: float = 0.2
    beta: float = 0.8

    # "*_topk" image score = mean of the top k% of pixels, so a small defect is not diluted by a large
    # normal area. 0.5% of a 128x128 map is ~82 pixels.
    k_percent: float = 0.5

    # "*_smoothmax": Gaussian sigma in pixels at 256 px input (PatchCore's value), scaled with img_size.
    smooth_sigma_at_256: float = 4.0

    # Image-level decision threshold, set on the anomaly scores of the held-out GOOD validation images, never on
    # test labels. Target: flag at most (100 - val_threshold_percentile)% = 5% of good images.
    # "conformal" (default): split-conformal quantile, the ceil((n+1)*0.95)-th smallest of the n calibration scores.
    #   If good test images are exchangeable with the calibration images, P(a new good image scores above it) <= 5%,
    #   whatever n. With n < 19 that order statistic does not exist; the largest score is used, which bounds the
    #   false-positive rate by 1/(n+1) instead, and metrics.json records n so this is visible.
    # "percentile": the plain 95th percentile with linear interpolation (results before the 200-epoch rerun). It sits
    #   below the conformal quantile, so with a few dozen images it flags more than 5% of good images on average.
    # Neither rule can fix a shift between validation and test good images (leather at 128 px): the guarantee
    # assumes there is none.
    threshold_rule: str = "conformal"
    val_threshold_percentile: float = 95.0

    # Localization IoU: per defective test image, binarize its top x% pixels and compare to the mask.
    iou_top_percent: float = 5.0

    # PatchCore baseline: share of training patches kept in the memory bank (greedy k-center coreset).
    # The paper reports 1-25%; 10% is the common default.
    patchcore_coreset_ratio: float = 0.1

    @property
    def smooth_sigma(self) -> float:
        return self.smooth_sigma_at_256 * self.img_size / 256
