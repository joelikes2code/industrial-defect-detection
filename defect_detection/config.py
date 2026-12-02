from dataclasses import dataclass


@dataclass
class Config:
    data_root: str = "data/mvtec_anomaly_detection"
    category: str = "bottle"  # any MVTec AD category folder name

    img_size: int = 128
    epochs: int = 20
    batch_size: int = 16
    lr: float = 1e-3
    val_split: float = 0.2  # share of the (all-good) train set held out for early stopping + thresholds
    early_stop_patience: int = 6

    # Weights of the layer2 / layer3 reconstruction-error maps. layer3 (deeper, more semantic) catches
    # structural defects; layer2 adds finer texture detail. 0.2/0.8 is the original notebook's choice.
    alpha: float = 0.2
    beta: float = 0.8

    # Image score = mean of the top k% of pixels of the RAW anomaly map, so a small defect is not
    # diluted by a large normal area. 0.5% of a 128x128 map is ~82 pixels.
    k_percent: float = 0.5

    # Image-level decision threshold: this percentile of the anomaly scores of the held-out GOOD
    # validation images. Chosen without ever looking at test labels.
    val_threshold_percentile: float = 95.0

    # Localization IoU: per defective test image, binarize its top x% pixels and compare to the mask.
    iou_top_percent: float = 5.0
