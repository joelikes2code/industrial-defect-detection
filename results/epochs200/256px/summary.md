MVTec AD, 256×256, mean ± std over seeds [0, 1, 2, 3, 4]. Score method: `std_smoothmax`. Epoch cap / cosine length: 200.

| Category | Image AUROC | Image AUROC 95% CI (test sampling) | Pixel AUROC | AUPRO@0.3 | IoU (top 5%) | Saliency pixel AUROC | Saliency AUPRO@0.3 | Recall @ val thr | FPR @ val thr |
|---|---|---|---|---|---|---|---|---|---|
| *Textures* | | | | | | | | | |
| grid | 0.659 ± 0.015 | 0.528–0.786 | 0.909 ± 0.002 | 0.739 ± 0.009 | 0.092 ± 0.002 | 0.605 ± 0.008 | 0.265 ± 0.014 | 0.168 ± 0.047 | 0.057 ± 0.021 |
| *Objects* | | | | | | | | | |
| capsule | 0.781 ± 0.009 | 0.674–0.884 | 0.982 ± 0.001 | 0.918 ± 0.002 | 0.127 ± 0.001 | 0.880 ± 0.009 | 0.654 ± 0.025 | 0.244 ± 0.113 | 0.026 ± 0.024 |
| screw | 0.702 ± 0.027 | 0.610–0.789 | 0.967 ± 0.001 | 0.875 ± 0.003 | 0.048 ± 0.001 | 0.780 ± 0.020 | 0.589 ± 0.024 | 0.262 ± 0.117 | 0.083 ± 0.051 |
| **Mean** | **0.714** | — | **0.953** | **0.844** | **0.089** | **0.755** | **0.503** | **0.225** | **0.055** |

Scoring ablation (same trained decoders, AUROC of each score method):

| Category | Image raw_topk | Image raw_smoothmax | Image std_topk | Image std_smoothmax | Pixel raw_topk | Pixel raw_smoothmax | Pixel std_topk | Pixel std_smoothmax |
|---|---|---|---|---|---|---|---|---|
| *Textures* | | | | | | | | |
| grid | 0.706 ± 0.012 | 0.667 ± 0.016 | 0.714 ± 0.012 | 0.659 ± 0.015 | 0.910 ± 0.002 | 0.906 ± 0.002 | 0.913 ± 0.002 | 0.909 ± 0.002 |
| *Objects* | | | | | | | | |
| capsule | 0.806 ± 0.010 | 0.775 ± 0.012 | 0.814 ± 0.011 | 0.781 ± 0.009 | 0.982 ± 0.001 | 0.982 ± 0.001 | 0.982 ± 0.001 | 0.982 ± 0.001 |
| screw | 0.711 ± 0.027 | 0.710 ± 0.023 | 0.705 ± 0.027 | 0.702 ± 0.027 | 0.966 ± 0.001 | 0.965 ± 0.001 | 0.967 ± 0.001 | 0.967 ± 0.001 |
| **Mean** | **0.741** | **0.718** | **0.744** | **0.714** | **0.952** | **0.951** | **0.954** | **0.953** |

Label-free selection: AUROC on good validation images vs. their CutPaste twins, and the real test AUROC of the method each seed selected:

| Category | Synthetic val raw_topk | Synthetic val raw_smoothmax | Synthetic val std_topk | Synthetic val std_smoothmax | Test image AUROC, val-selected | Test image AUROC, fixed default (std_smoothmax) |
|---|---|---|---|---|---|---|
| *Textures* | | | | | | |
| grid | 0.932 ± 0.015 | 0.901 ± 0.026 | 0.932 ± 0.015 | 0.892 ± 0.029 | 0.710 ± 0.014 | 0.659 ± 0.015 |
| *Objects* | | | | | | |
| capsule | 0.988 ± 0.006 | 0.970 ± 0.012 | 0.990 ± 0.006 | 0.972 ± 0.012 | 0.814 ± 0.011 | 0.781 ± 0.009 |
| screw | 0.987 ± 0.011 | 0.980 ± 0.015 | 0.985 ± 0.012 | 0.979 ± 0.015 | 0.713 ± 0.023 | 0.702 ± 0.027 |
| **Mean** | **0.969** | **0.951** | **0.969** | **0.948** | **0.746** | **0.714** |
