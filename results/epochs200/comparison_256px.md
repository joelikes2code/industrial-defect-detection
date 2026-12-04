Image AUROC, 200 epochs minus 100 epochs, MVTec AD 256×256, seed-averaged. 95% intervals from 10000 stratified bootstrap resamples of the test images: paired (both methods on the same resample) and, for comparison, unpaired. The verdict uses the paired interval.

| Category | 100 epochs | 200 epochs | Difference | Paired 95% CI | Unpaired 95% CI | Verdict |
|---|---|---|---|---|---|---|
| *Textures* | | | | | | |
| grid | 0.672 | 0.659 | -0.012 | -0.055 to +0.028 | -0.190 to +0.175 | no clear difference |
| *Objects* | | | | | | |
| capsule | 0.712 | 0.781 | +0.069 | +0.037 to +0.106 | -0.096 to +0.235 | 200 epochs better |
| screw | 0.625 | 0.702 | +0.078 | +0.012 to +0.142 | -0.056 to +0.205 | 200 epochs better |
| **Mean** | 0.669 | 0.714 | +0.045 | +0.017 to +0.073 | -0.050 to +0.138 | 200 epochs better |

Verdicts: 200 epochs better: 2, no clear difference: 1.
Median CI width: paired 0.082, unpaired 0.331.
