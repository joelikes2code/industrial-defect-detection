Image AUROC, 200 epochs minus 100 epochs, MVTec AD 128×128, seed-averaged. 95% intervals from 10000 stratified bootstrap resamples of the test images: paired (both methods on the same resample) and, for comparison, unpaired. The verdict uses the paired interval.

| Category | 100 epochs | 200 epochs | Difference | Paired 95% CI | Unpaired 95% CI | Verdict |
|---|---|---|---|---|---|---|
| *Textures* | | | | | | |
| grid | 0.644 | 0.664 | +0.020 | -0.012 to +0.055 | -0.156 to +0.201 | no clear difference |
| *Objects* | | | | | | |
| capsule | 0.739 | 0.781 | +0.042 | +0.018 to +0.069 | -0.117 to +0.205 | 200 epochs better |
| screw | 0.689 | 0.720 | +0.030 | -0.010 to +0.073 | -0.095 to +0.152 | no clear difference |
| **Mean** | 0.691 | 0.721 | +0.031 | +0.011 to +0.050 | -0.061 to +0.122 | 200 epochs better |

Verdicts: 200 epochs better: 1, no clear difference: 2.
Median CI width: paired 0.067, unpaired 0.323.
