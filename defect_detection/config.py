from dataclasses import dataclass


@dataclass
class Config:
    data_root: str = "data/mvtec_anomaly_detection"
    category: str = "bottle"  # any MVTec AD category folder name

    img_size: int = 128
    # An upper bound: early stopping on validation loss decides. With a cap of 20 every run ended at the
    # cap, partly because the cosine schedule drives the LR to zero exactly at the last epoch.
    epochs: int = 100
    batch_size: int = 16
    lr: float = 1e-3
    val_split: float = 0.2  # share of the (all-good) train set held out (see `holdout`)
    # How the held-out good images are used. "shared" (the published results): the same images pick the best
    # epoch AND set the decision threshold and the CutPaste score selection. Picking the epoch with the lowest
    # loss on them biases their anomaly scores low, so the threshold comes out too low and the false-positive
    # rate on new good images too high. "split": a random half picks the epoch, the other half (never seen by
    # training or early stopping) sets the threshold and the selection. The training images are the same either
    # way, so comparing the two isolates the bias; the price is half as many images behind each decision.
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

    # Image-level decision threshold: this percentile of the anomaly scores of the held-out GOOD
    # validation images. Chosen without ever looking at test labels.
    val_threshold_percentile: float = 95.0

    # Localization IoU: per defective test image, binarize its top x% pixels and compare to the mask.
    iou_top_percent: float = 5.0

    # PatchCore baseline: share of training patches kept in the memory bank (greedy k-center coreset).
    # The paper reports 1-25%; 10% is the common default.
    patchcore_coreset_ratio: float = 0.1

    @property
    def smooth_sigma(self) -> float:
        return self.smooth_sigma_at_256 * self.img_size / 256
