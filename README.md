# Explainable Industrial Defect Detection

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/joelikes2code/industrial-defect-detection/blob/main/notebooks/industrial_defect_detection.ipynb)

Unsupervised visual inspection on [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad): a model
trained **only on defect-free products** flags defective ones and shows *where* the defect is, with no defect
examples needed for training.

![Example detections: original, feature-reconstruction heatmap, gradient saliency, ground-truth mask](results/bottle/examples.png)

## Method

1. **Frozen encoder.** An ImageNet-pretrained ResNet18 extracts `layer2` (128 ch) and `layer3` (256 ch) feature maps.
   It is never trained.
2. **Feature decoders.** One small bottleneck decoder per level (1×1 compress → 3×3 → 1×1 restore) learns to
   reconstruct those features from images of *good* products. Halving the channels keeps it from learning
   the identity, which would reconstruct defects too.
3. **Anomaly map.** The per-location reconstruction error, upsampled to the image and combined as
   `0.2 · layer2 + 0.8 · layer3`. Defects are what the decoders have never seen, so they reconstruct badly.
4. **Image score.** The mean of the top 0.5% of the raw anomaly map, so a small defect is not averaged away by
   the large normal area around it.
5. **Explanations.** The anomaly map itself, plus a gradient saliency map (|∂score/∂pixel|) for comparison.

Because the encoder is frozen and there is no augmentation, its features are computed once and only the
decoders are trained. A 5-seed run takes about 3 minutes on a laptop CPU.

## Results: MVTec AD `bottle`

Test set: 83 images (63 defective across 3 defect types, 20 good). Mean ± std over **5 seeds**
(each seed changes decoder initialization, batch order and the train/validation split of the good images).
128×128 input, CPU.

| Metric | Value |
|---|---|
| **Image AUROC**: defective images ranked above good ones | **0.961 ± 0.003** |
| **Pixel AUROC**: anomaly map, all test pixels | **0.970 ± 0.000** |
| IoU, top 5% of anomaly map vs. mask (defective images) | 0.348 ± 0.003 |
| Pixel AUROC, gradient saliency | 0.861 ± 0.001 |
| IoU, top 5% of saliency vs. mask (defective images) | 0.185 ± 0.002 |
| Defect recall at validation threshold | 0.71 ± 0.16 |
| False-positive rate on good images at validation threshold | 0.06 ± 0.02 |

The decision threshold is the 95th percentile of anomaly scores on held-out **good** validation images.
No threshold is fitted on test labels. Full numbers per seed, plus training curves:
[`results/bottle/metrics.json`](results/bottle/metrics.json).

<img src="results/bottle/roc.png" width="380" alt="Image-level ROC curves for 5 seeds">

**How to read these numbers:**
- **The heatmap is a better explanation than gradient saliency** (pixel AUROC 0.97 vs. 0.86, IoU 0.35 vs. 0.18).
  Saliency is noisy and spreads over the whole bottle interior. The reconstruction error lands on the defect.
- **Ranking is strong, but the hard accept/reject decision is the weak point.** With only 41 good validation
  images, the 95th-percentile threshold varies a lot from seed to seed, and recall swings with it (0.71 ± 0.16).
  Small defects (`broken_small`) are the ones that slip under it, as in the figure above.
- **Context:** state-of-the-art methods such as PatchCore reach about 1.00 image AUROC on `bottle` at higher
  resolution. This project is a compact, explainable baseline, not a state-of-the-art claim.

## What changed from the original Colab notebook

The project began as an exploratory Colab notebook, kept unchanged (outputs stripped) in
[`notebooks/archive/`](notebooks/archive/original_colab_exploration.ipynb). Its final cell reported
**image AUROC 0.28**, worse than random. Rerunning its saved per-image scores with the right labels gave
**0.93**. The model was fine; the evaluation was not:

1. **Inverted labels.** `ImageFolder` numbers class folders alphabetically. In the test folder
   (`broken_large, broken_small, contamination, good`), `good` is index **3**. The notebook read the index from the
   *train* folder, which contains only `good` and so maps it to 0, and as a result scored `broken_large` as the
   good class. Earlier cells hid this with a "flip the score if AUROC < 0.5" step. Now labels come from folder
   **names** (`defect_detection/data.py`), and a unit test with defect folders sorting on both sides of `good`
   guards against it.
2. **Scoring normalized maps.** The image score was taken *after* min-max normalizing each anomaly map. That
   stretches a good image's faint noise to the same 0–1 range as a real defect, and the cross-image magnitude
   the score depends on is lost. Scoring the raw map instead: **0.961 ± 0.003 vs. 0.911 ± 0.031**
   (kept as the `image_auroc_normalized_maps` ablation in `metrics.json`). Normalization is now used only
   for display, which is why good images still show "hot" spots in the figure. Compare their raw scores instead.
3. **Thresholds tuned on the test set** (Youden index / percentiles of test scores), which makes F1 and accuracy
   optimistic. The threshold now comes from good validation images only.
4. **IoU averaged over good images**, whose empty masks always give IoU = 0. IoU is now averaged over defective
   images only.

Plus: seeded multi-run evaluation, early stopping on validation loss, and a package instead of copy-pasted cells.

## Usage

```bash
git clone https://github.com/joelikes2code/industrial-defect-detection.git
cd industrial-defect-detection
python -m venv .venv && .venv/Scripts/activate      # Windows; on Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

**Data.** MVTec AD is licensed CC BY-NC-SA 4.0 and is not included. Download it from the
[MVTec website](https://www.mvtec.com/company/research/datasets/mvtec-ad) (a single category such as `bottle`,
about 150 MB, is enough) and place it like this:

```
data/mvtec_anomaly_detection/bottle/{train/good, test/<defect types + good>, ground_truth/<defect types>}
```

**Run:**
```bash
python -m defect_detection.run --category bottle --seeds 0 1 2 3 4   # writes results/bottle/
pytest tests                                                         # 11 tests, no dataset or download needed
```
Other MVTec categories work with `--category <name>`. The α/β layer weights and top-k were chosen on `bottle`
in the original notebook and are not tuned for other categories.

Or open the [notebook](notebooks/industrial_defect_detection.ipynb) in Colab with the badge above. It clones
this repo and reads the dataset from your Google Drive.

## Project structure

```
defect_detection/
  config.py     all hyperparameters, with the reasoning behind each
  data.py       MVTec loader: labels and masks from folder names
  model.py      frozen ResNet18 features + bottleneck decoders
  scoring.py    anomaly map, raw top-k image score, IoU
  train.py      one-off feature extraction, decoder training with early stopping
  evaluate.py   image/pixel AUROC, validation-threshold metrics, gradient saliency
  visualize.py  example grid and ROC figures
  run.py        multi-seed CLI
notebooks/      Colab-ready notebook; archive/ holds the original exploration
results/        committed metrics and figures for bottle
tests/          unit tests on a synthetic MVTec-style folder
```

## Limitations

- One category (`bottle`), one small test set (83 images): seed-to-seed spread is reported, but the test-set
  sampling uncertainty is larger than that spread.
- 128×128 input, chosen for CPU speed. Thin defects lose detail; MVTec work usually uses 224–256 px.
- Every seed reached its best validation loss at the final epoch (20), so the decoders are probably not fully
  converged. Training longer was not explored, to avoid tuning against the test set.
- The validation threshold rests on only 41 good images. A deployment would need a much larger normal set to
  fix a reliable operating point.
