# Explainable Industrial Defect Detection

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/joelikes2code/industrial-defect-detection/blob/main/notebooks/industrial_defect_detection.ipynb)

Unsupervised visual inspection on [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad): a model
trained **only on defect-free products** flags defective ones and shows *where* the defect is, with no defect
examples needed for training.

**Start here:** the project began as a notebook that reported image AUROC **0.28**, worse than random. The model
was fine; the evaluation had three bugs (inverted labels, scoring normalized maps, thresholds tuned on the test set).
Fixing them gave 0.96 on the same model. The [postmortem](#what-changed-from-the-original-colab-notebook) explains
each one and the test that now guards against it.

![Example detections: original, feature-reconstruction heatmap, gradient saliency, ground-truth mask](results/bottle/examples.png)

## Method

1. **Frozen encoder.** An ImageNet-pretrained ResNet18 extracts `layer2` (128 ch) and `layer3` (256 ch) feature maps.
   It is never trained.
2. **Feature decoders.** One small bottleneck decoder per level (1×1 compress → 3×3 → 1×1 restore) learns to
   reconstruct those features from images of *good* products. Halving the channels keeps it from learning
   the identity, which would reconstruct defects too.
3. **Anomaly map.** The per-location reconstruction error, upsampled to the image and combined as
   `0.2 · layer2 + 0.8 · layer3`. Defects are what the decoders have never seen, so they reconstruct badly.
4. **Image score.** Default `std_smoothmax`: each level's error is z-scored with training-image statistics, the
   two are averaged, and the score is the maximum of the Gaussian-smoothed map. This default was fixed **before**
   the full benchmark was run. The other three combinations of the two choices (raw `0.2/0.8` weighting instead of
   z-scoring, and/or the mean of the top 0.5% of pixels instead of the smoothed max) are always reported as ablations, and a label-free selector picks among them using CutPaste-style synthetic
   defects pasted onto good validation images (no test labels).
5. **Explanations.** The anomaly map itself, plus a gradient saliency map (|∂score/∂pixel|) for comparison.
6. **Baseline.** PatchCore (10% coreset memory bank, nearest-patch distance) on the **same** frozen
   `layer2`+`layer3` features, so the comparison isolates the method rather than the backbone.

Because the encoder is frozen and there is no augmentation, its features are computed once and only the
decoders are trained. Training runs up to 100 epochs with early stopping on validation loss. That cap turned out
to be too short for some categories (see [follow-up experiments](#follow-up-experiments)); the headline benchmark
below still uses it.

## Results: MVTec AD `bottle`

Test set: 83 images (63 defective across 3 defect types, 20 good). Mean ± std over **5 seeds**
(each seed changes decoder initialization, batch order and the train/validation split of the good images).
128×128 input, CPU. *This is the first, earlier configuration (20 epochs, raw top-k score); it is kept because
it documents the notebook fixes below. With the current configuration `bottle` reaches 0.978 image AUROC at
128 px (see the full benchmark).*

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
- **Context:** the PatchCore baseline on the same features reaches 0.998 on `bottle` at 128 px and 1.000 at 256 px.

## Results: all 15 MVTec AD categories

One model per category (the standard protocol), no per-category tuning, **5 seeds**, Colab Tesla T4.
Each cell is the mean over the 15 per-category means (each of those a mean over 5 seeds).
Pixel metrics (pixel AUROC, AUPRO, IoU) are computed **at the input resolution**: ground-truth masks are resized
(nearest neighbour) to 128 or 256 px, not scored at MVTec's original 700–1024 px. Published pixel-level numbers
usually use full resolution, so these are not directly comparable to them.

| Method | Input | Image AUROC | Pixel AUROC | AUPRO@0.3 | IoU (top 5%) | Recall @ val thr | FPR @ val thr | Time |
|---|---|---|---|---|---|---|---|---|
| Reconstruction (this project) | 128×128 | 0.879 | 0.935 | 0.777 | 0.209 | 0.656 | 0.110 | 32 min |
| Reconstruction (this project) | 256×256 | 0.852 | 0.944 | 0.857 | 0.219 | 0.603 | 0.090 | 68 min |
| PatchCore baseline, same features | 128×128 | 0.940 | 0.956 | 0.803 | 0.232 | 0.827 | 0.132 | 13 min |
| PatchCore baseline, same features | 256×256 | **0.977** | **0.978** | **0.927** | **0.267** | **0.929** | 0.137 | 75 min |

Image AUROC per category:

| Category | Recon 128 | PatchCore 128 | Recon 256 | PatchCore 256 |
|---|---|---|---|---|
| carpet | 0.848 | 0.940 | 0.893 | 0.983 |
| grid | 0.644 | 0.731 | 0.672 | 0.971 |
| leather | 1.000 | 1.000 | 0.996 | 1.000 |
| tile | 0.981 | 0.999 | 0.886 | 0.994 |
| wood | 0.960 | 0.969 | 0.974 | 0.991 |
| bottle | 0.978 | 0.998 | 0.990 | 1.000 |
| cable | 0.910 | 0.991 | 0.789 | 0.983 |
| capsule | 0.739 | 0.901 | 0.712 | 0.976 |
| hazelnut | 0.978 | 0.991 | 0.974 | 1.000 |
| metal_nut | 0.926 | 0.976 | 0.927 | 0.998 |
| pill | 0.792 | 0.834 | 0.834 | 0.936 |
| screw | 0.689 | 0.843 | 0.625 | 0.944 |
| toothbrush | 0.951 | 0.980 | 0.893 | 0.936 |
| transistor | 0.928 | 0.991 | 0.780 | 0.986 |
| zipper | 0.855 | 0.950 | 0.829 | 0.957 |
| **Mean** | **0.879** | **0.940** | **0.852** | **0.977** |

Full tables with ± std over seeds, bootstrap 95% CIs, the scoring ablation and the label-free selection:
[`results/128px/summary.md`](results/128px/summary.md), [`results/256px/summary.md`](results/256px/summary.md),
[`results/patchcore_128px/summary.md`](results/patchcore_128px/summary.md),
[`results/patchcore_256px/summary.md`](results/patchcore_256px/summary.md). Each category folder holds per-seed
metrics, training curves, ROC curves and the per-image test scores.

**How to read these numbers:**
- **PatchCore wins, clearly, but not on every category.** On the same frozen features, PatchCore at 256 px beats
  the reconstruction model by 0.125 image AUROC (paired bootstrap 95% CI 0.108 to 0.144). Per category, the paired
  interval excludes zero on 11 of 15; on leather, wood, bottle and toothbrush the two are statistically
  indistinguishable (at 128 px: 9 of 15). Its point estimate is never lower, but that is not the same as being
  better everywhere. Both methods score the same test images, so the comparison resamples images once and scores
  both on each resample, which cancels shared difficulty and narrows the intervals (median width 0.11 vs. 0.14
  unpaired). See [`results/comparison_256px.md`](results/comparison_256px.md) and
  [`results/comparison_128px.md`](results/comparison_128px.md), made from the saved scores by
  `python -m defect_detection.compare`. The reconstruction model is a well-instrumented learning baseline, not a
  competitive method. A plausible reason, **not tested here**: PatchCore compares each
  test patch directly with stored normal patches, while the decoders must learn to reconstruct normal features and
  partly generalize to reconstructing defects as well.
- **Seed spread is small; test-set sampling is not.** Seed-to-seed std of image AUROC is at most 0.03, but the
  bootstrap 95% CI of one category's reconstruction image AUROC has a median half-width of 0.05 (128 px) to 0.07
  (256 px), up to 0.13 on grid, so per-category differences below about 0.05 should not be over-read. To compare two
  methods, use the paired intervals above rather than overlapping per-method CIs.
- **Localization is stronger than detection for reconstruction.** Screw and capsule reach pixel AUROC 0.94–0.98
  but image AUROC 0.62–0.74: the map finds the defects, but the image score cannot separate them from scattered
  high spots on good images.
- **256 px improves localization but not detection** for reconstruction: AUPRO rises from 0.777 to 0.857, yet image
  AUROC falls from 0.879 to 0.852, driven by tile, cable, transistor and toothbrush. PatchCore improves on both.
- **The pre-registered score is not the best one at 256 px.** Top-k beats `std_smoothmax` (0.866 vs. 0.852). The
  headline stays the pre-registered default. The label-free CutPaste selector, which never sees test labels,
  recovers most of the gap (0.865); at 128 px all four scores are within 0.002, so the choice matters little there.
  How often it picks the right method, and where it is guessing: [follow-up experiments](#does-the-label-free-selector-pick-the-right-score-on-textures-mostly-on-objects-it-often-cannot-tell).
- **The heatmap beats gradient saliency on all 15 categories** at both sizes (pixel AUROC 0.935 vs. 0.778 at 128 px).
- **100 epochs was not enough.** Best validation loss came at epoch 92–100 of the 100-epoch cap, which the cosine
  schedule alone could explain. Rerunning grid, screw and capsule with a 200-epoch schedule settled it: best
  validation loss fell another 28–39% and image AUROC rose on capsule and screw. See
  [follow-up experiments](#follow-up-experiments). The tables above are still the 100-epoch run.
- **The validation threshold is the weak operating point.** It rests on 12–78 good validation images per category (leather at 128 px still
  flags 57% of good test images despite AUROC 1.00), and recall
  at that threshold (0.60–0.66 for reconstruction) is far below what the AUROC suggests.

An earlier Kaggle run with a 20-epoch cap and the raw top-k score reached 0.809 (128 px) and 0.766 (256 px). Raising
the cap with early stopping and the scoring changes account for the difference.

## Follow-up experiments

Three questions the benchmark left open. The first two were run on a Kaggle Tesla T4 with
[`kaggle/run_benchmark_kernel.py`](kaggle/run_benchmark_kernel.py) (`RUN = "followups"`), the same 5 seeds and the
same train/validation splits as the headline run, so each test image is scored by both runs and the comparisons are
paired. The headline run was on Colab and these on Kaggle; the training code for the default `shared` setting is
unchanged between the two commits, but GPU nondeterminism means small differences are not all due to the setting.

### Is 100 epochs enough? No.

The three categories where reconstruction is weakest (grid, screw, capsule), retrained with `--epochs 200`, which
also stretches the cosine schedule to 200 epochs. Everything else is unchanged.

| Input | Category | Best epoch, 100 → 200 cap | Best val loss | Image AUROC, 100 → 200 | Difference (paired 95% CI) | AUPRO@0.3, 100 → 200 |
|---|---|---|---|---|---|---|
| 128×128 | grid | 92–98 → 167–177 | −31% | 0.644 → 0.664 | +0.020 (−0.012 to +0.055) | 0.407 → 0.405 |
| 128×128 | capsule | 98–100 → 182–188 | −28% | 0.739 → 0.781 | **+0.042 (+0.018 to +0.069)** | 0.769 → 0.776 |
| 128×128 | screw | 97–100 → 188–192 | −32% | 0.689 → 0.720 | +0.030 (−0.010 to +0.073) | 0.795 → 0.840 |
| 128×128 | **Mean** | | | 0.691 → 0.721 | **+0.031 (+0.011 to +0.050)** | |
| 256×256 | grid | 92–98 → 156–179 | −30% | 0.672 → 0.659 | −0.012 (−0.055 to +0.028) | 0.733 → 0.739 |
| 256×256 | capsule | 96–98 → 185–191 | −32% | 0.712 → 0.781 | **+0.069 (+0.037 to +0.106)** | 0.907 → 0.918 |
| 256×256 | screw | 97–100 → 189–191 | −39% | 0.625 → 0.702 | **+0.078 (+0.012 to +0.142)** | 0.843 → 0.875 |
| 256×256 | **Mean** | | | 0.669 → 0.714 | **+0.045 (+0.017 to +0.073)** | |

Best epoch is the range over the 5 seeds; best validation loss is the change in its seed mean. Bold: the paired
interval excludes zero. Full tables: [`results/epochs200/`](results/epochs200/) (`128px/summary.md`,
`256px/summary.md`, and the paired comparisons `comparison_{128,256}px.md`, made with `compare.compare_runs` from the
saved test scores).

- **The decoders were still learning at epoch 100.** Validation loss kept falling well past it, by roughly a third,
  in every category at both sizes. With the 200-epoch schedule, early stopping ended every run before the cap
  (epoch 156–195); at 100 epochs, 11 of the 30 runs hit the cap.
- **Lower loss helped detection on objects, not on grid.** Capsule and screw gained 0.03–0.08 image AUROC (3 of 4
  intervals exclude zero), localization improved with them (screw AUPRO +0.03 to +0.05), and recall at the
  validation threshold rose (at 256 px from 0.13 to 0.24 on capsule and 0.16 to 0.26 on screw). Grid did not move:
  its weak image score is not a training-length problem.
- **It does not change the comparison with PatchCore.** Even after the gain, capsule (0.781) and screw (0.702) at
  256 px stay far below PatchCore (0.976 and 0.944).
- **Not yet known:** whether the other 12 categories gain too (the headline tables are still at 100 epochs), and
  whether 200 is itself enough. A best epoch at 78–96% of the cap is again partly what a cosine schedule
  produces, since the learning rate is small by then. A 200-epoch rerun of the full benchmark is the next step; at
  256 px these three categories took 4–6 min each for 5 seeds.

### Does reusing the held-out images bias the threshold? Not measurably; their number matters more.

By default (`--holdout shared`) the same held-out good images serve for early stopping *and* for the validation
threshold and the label-free score selection. `--holdout split` gives each half of them, so the threshold is set on
images the model was never selected on. All 15 categories, 100 epochs:

| Input | Held-out images | Image AUROC | Recall @ val thr | FPR @ val thr |
|---|---|---|---|---|
| 128×128 | shared (headline) | 0.879 | 0.656 | 0.110 |
| 128×128 | split | 0.879 | 0.682 | 0.142 |
| 256×256 | shared (headline) | 0.852 | 0.603 | 0.090 |
| 256×256 | split | 0.851 | 0.631 | 0.108 |

- **Detection is unchanged.** The mean image AUROC differs by less than 0.001 at both sizes (paired 95% CI within
  ±0.0003), and per category by at most 0.001.
- **The threshold gets looser, not stricter.** With half the images (6–39 per category; toothbrush has 6), the 95th
  percentile threshold falls in most categories (11 of 15 at 128 px, 12 of 15 at 256 px), so recall rises a little and the false-positive rate on good test images rises further
  above the nominal 5% (toothbrush 128 px: 0.02 → 0.12; leather 128 px: 0.57 → 0.68). The likely reason, *not
  tested separately*, is the smaller calibration set rather than the removal of reuse.
- So the weak operating point comes from too few good images, not from reusing them. The published numbers keep the
  `shared` default. Full tables: [`results/holdout_split/`](results/holdout_split/).

### Does the label-free selector pick the right score? On textures mostly; on objects it often cannot tell.

This one needs no new run: `python -m defect_detection.selection` reads the saved `metrics.json` files. For every
seed it compares the score method the CutPaste selector chose, without any test label, with the method that turned
out best on the real test set. Headline runs, 100 epochs, 15 categories × 5 seeds:

| Input | Selector picks the test-best method | Random pick (expected) | Hits where the choice matters (spread ≥ 0.01) | Image AUROC lost vs. test-best: selector / fixed default / random | Picks decided by a tie |
|---|---|---|---|---|---|
| 128×128 | 38 of 75 (51%) | 34% | 4 of 13 | 0.002 / 0.004 / 0.003 | 35 of 75 |
| 256×256 | 44 of 75 (59%) | 29% | 31 of 57 | 0.003 / 0.016 / 0.010 | 24 of 75 |

Spread is the test AUROC of the best minus the worst of the four methods for that seed. Full per-category tables
(which method was picked, which was best, hits, regret): [`results/cutpaste_selection.md`](results/cutpaste_selection.md).

- **At 256 px it is worth having.** The methods differ there (mean spread 0.020), and the selector gives up 0.003
  image AUROC to the hindsight-best method against 0.016 for the fixed default, about 80% of the gap closed
  without a test label. It also hits slightly more often than the best single method chosen with hindsight
  (`std_topk`, 55%). At 128 px the four methods are within 0.006 on average, so the choice barely matters and the
  hit rate there is mostly noise (in the 13 seeds where the choice did matter, it was right 4 times).
- **It works on textures and struggles on objects.** Textures: 18 and 19 of 25 hits (carpet and tile right on 18 of
  20 seeds across both sizes). Objects: 20 and 25 of 50. On objects the CutPaste task is too easy: at 128 px all
  four methods score about 0.98–1.00 synthetic AUROC on every object, and in 30 of 50 object seeds at 128 px (19 of 50 at 256 px) the top
  synthetic AUROCs tie exactly, so the tie-break (the configured default, then `raw_topk`) makes the pick, not the
  data. A pasted patch on a clean object stands out far more than, say, damage to a screw thread.
- **Fewer selection images make it worse.** With `--holdout split` (half the held-out images) the hit rate falls to
  39% and 49%, and tie-decided picks rise to 52 and 36 of 75. The three 200-epoch categories: 6 and 9 of 15.
- **Caveats.** The test-best label is itself noisy: the gaps between methods (0.006–0.020) are well inside the
  per-category bootstrap CI half-width (0.05–0.07), and the 5 seeds of a category share one test set, so the pooled
  hit rate is not from independent trials. A possible fix, *not tested*: harder synthetic defects on objects
  (smaller, lower-contrast or blended patches) so the selector is not saturated.

The analysis is scripted so it can be regenerated on the 200-epoch rerun: `python -m defect_detection.selection
--runs <run dirs>` (the defaults are the headline runs, plus the follow-up runs as summary rows).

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
pytest tests                                                         # 28 tests, no dataset or download needed
```
Other MVTec categories work with `--category <name>`. The α/β layer weights and top-k were chosen on `bottle`
in the original notebook and are not tuned for other categories.

**Full benchmark** (all 15 categories, 5 seeds; on a T4 GPU about 30 min at 128 px and 70 min at 256 px for
reconstruction, 13 and 75 min for PatchCore; much longer on CPU):
```bash
python -m defect_detection.benchmark --img-size 128 --seeds 0 1 2 3 4                    # results/128px/
python -m defect_detection.benchmark --img-size 128 --seeds 0 1 2 3 4 --method patchcore # results/patchcore_128px/
```
`--resume` skips categories already in the run's `summary.json`. Once both methods have run at a size,
`python -m defect_detection.compare --img-size 128 256` writes the paired comparison from the saved test scores.
`--epochs N` sets the epoch cap and the cosine-schedule length together. `--holdout split` uses one half of the
held-out good images for early stopping and the other half for the threshold and score selection (default `shared`,
as in the published results; see `Config.holdout`). Use a separate `--out` for each setting. The committed results were produced with
[`notebooks/colab_benchmark.ipynb`](notebooks/colab_benchmark.ipynb), which copies MVTec AD from Google Drive to
the runtime's local disk and runs all four jobs. `kaggle/` holds an equivalent Kaggle GPU job, which clones this repo
at a pinned commit (`kaggle kernels push -p kaggle --accelerator NvidiaTeslaT4`).

Or open the [notebook](notebooks/industrial_defect_detection.ipynb) in Colab with the badge above. It clones
this repo and reads the dataset from your Google Drive.

## Project structure

```
defect_detection/
  config.py     all hyperparameters, with the reasoning behind each
  data.py       MVTec loader: labels and masks from folder names
  model.py      frozen ResNet18 features + bottleneck decoders
  scoring.py    anomaly maps and the four image-score methods
  train.py      one-off feature extraction, decoder training with early stopping
  evaluate.py   image/pixel AUROC, AUPRO, bootstrap CIs, validation-threshold metrics, gradient saliency
  patchcore.py  PatchCore baseline on the same features
  synthetic.py  CutPaste-style synthetic defects for label-free score selection
  visualize.py  example grid and ROC figures
  run.py        multi-seed CLI for one category
  benchmark.py  all 15 categories, one shared encoder, summary tables
  compare.py    paired bootstrap of the AUROC difference between two runs, from saved scores
  selection.py  how often the label-free CutPaste selector picks the test-best score, from saved metrics
kaggle/         GPU job script and metadata (same experiments as the Colab notebook)
notebooks/      Colab-ready notebook; archive/ holds the original exploration
results/        bottle/ (early CPU run, with figures); {128px,256px} and patchcore_{128px,256px} (full benchmark);
                epochs200/ and holdout_split/ (follow-up experiments); cutpaste_selection.md (selector check)
tests/          unit tests on a synthetic MVTec-style folder
```

## Limitations

- Test sets are small (12–60 good images per category). The ± values are seed-to-seed spread; the test-set
  sampling uncertainty is larger, especially for recall and FPR on categories such as toothbrush and wood.
- Hyperparameters (layer weights, top-k, epochs) were chosen on `bottle` only and applied unchanged everywhere.
- The headline benchmark uses a 100-epoch cap, which is too short at least for capsule and screw (up to +0.08 image
  AUROC at 200 epochs; see [follow-up experiments](#follow-up-experiments)). The other 12 categories have not been
  rerun. PatchCore is the stronger method on these features regardless.
- Pixel metrics are at input resolution (128 or 256 px), not MVTec's full resolution.
- The validation threshold rests on a few dozen good images per category and fails outright on leather at 128 px.
  A deployment would need a much larger normal set to fix a reliable operating point.

## License

Code: [MIT](LICENSE). The MVTec AD dataset is not included and is licensed separately under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (non-commercial use only).
