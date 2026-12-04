MVTec AD, 128×128, mean ± std over seeds [0, 1, 2, 3, 4]. Score method: `std_smoothmax`. Epoch cap / cosine length: 200.

| Category | Image AUROC | Image AUROC 95% CI (test sampling) | Pixel AUROC | AUPRO@0.3 | IoU (top 5%) | Saliency pixel AUROC | Saliency AUPRO@0.3 | Recall @ val thr | FPR @ val thr |
|---|---|---|---|---|---|---|---|---|---|
| *Textures* | | | | | | | | | |
| grid | 0.664 ± 0.014 | 0.532–0.790 | 0.690 ± 0.003 | 0.405 ± 0.011 | 0.030 ± 0.001 | 0.647 ± 0.010 | 0.282 ± 0.014 | 0.249 ± 0.074 | 0.095 ± 0.048 |
| *Objects* | | | | | | | | | |
| capsule | 0.781 ± 0.007 | 0.674–0.882 | 0.968 ± 0.001 | 0.776 ± 0.007 | 0.113 ± 0.001 | 0.866 ± 0.007 | 0.579 ± 0.015 | 0.284 ± 0.040 | 0.087 ± 0.000 |
| screw | 0.720 ± 0.014 | 0.624–0.808 | 0.957 ± 0.004 | 0.840 ± 0.012 | 0.045 ± 0.003 | 0.676 ± 0.049 | 0.462 ± 0.047 | 0.254 ± 0.045 | 0.078 ± 0.027 |
| **Mean** | **0.721** | — | **0.872** | **0.673** | **0.063** | **0.730** | **0.441** | **0.262** | **0.087** |

Scoring ablation (same trained decoders, AUROC of each score method):

| Category | Image raw_topk | Image raw_smoothmax | Image std_topk | Image std_smoothmax | Pixel raw_topk | Pixel raw_smoothmax | Pixel std_topk | Pixel std_smoothmax |
|---|---|---|---|---|---|---|---|---|
| *Textures* | | | | | | | | |
| grid | 0.668 ± 0.017 | 0.662 ± 0.016 | 0.660 ± 0.014 | 0.664 ± 0.014 | 0.722 ± 0.002 | 0.717 ± 0.002 | 0.695 ± 0.003 | 0.690 ± 0.003 |
| *Objects* | | | | | | | | |
| capsule | 0.777 ± 0.008 | 0.780 ± 0.008 | 0.778 ± 0.007 | 0.781 ± 0.007 | 0.970 ± 0.001 | 0.969 ± 0.001 | 0.969 ± 0.001 | 0.968 ± 0.001 |
| screw | 0.725 ± 0.014 | 0.721 ± 0.015 | 0.725 ± 0.014 | 0.720 ± 0.014 | 0.957 ± 0.003 | 0.956 ± 0.003 | 0.958 ± 0.004 | 0.957 ± 0.004 |
| **Mean** | **0.723** | **0.721** | **0.721** | **0.721** | **0.883** | **0.881** | **0.874** | **0.872** |

Label-free selection: AUROC on good validation images vs. their CutPaste twins, and the real test AUROC of the method each seed selected:

| Category | Synthetic val raw_topk | Synthetic val raw_smoothmax | Synthetic val std_topk | Synthetic val std_smoothmax | Test image AUROC, val-selected | Test image AUROC, fixed default (std_smoothmax) |
|---|---|---|---|---|---|---|
| *Textures* | | | | | | |
| grid | 0.925 ± 0.028 | 0.915 ± 0.030 | 0.932 ± 0.026 | 0.925 ± 0.029 | 0.660 ± 0.014 | 0.664 ± 0.014 |
| *Objects* | | | | | | |
| capsule | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.781 ± 0.007 | 0.781 ± 0.007 |
| screw | 0.998 ± 0.003 | 0.998 ± 0.004 | 0.999 ± 0.003 | 0.998 ± 0.004 | 0.722 ± 0.011 | 0.720 ± 0.014 |
| **Mean** | **0.975** | **0.971** | **0.977** | **0.974** | **0.721** | **0.721** |
