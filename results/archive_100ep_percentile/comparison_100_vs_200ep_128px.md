Image AUROC, 200 epochs minus 100 epochs, MVTec AD 128×128, seed-averaged. 95% intervals from 10000 stratified bootstrap resamples of the test images: paired (both methods on the same resample) and, for comparison, unpaired. The verdict uses the paired interval.

| Category | 100 epochs | 200 epochs | Difference | Paired 95% CI | Unpaired 95% CI | Verdict |
|---|---|---|---|---|---|---|
| *Textures* | | | | | | |
| carpet | 0.848 | 0.836 | -0.012 | -0.024 to -0.003 | -0.106 to +0.084 | 100 epochs better |
| grid | 0.644 | 0.663 | +0.020 | -0.013 to +0.053 | -0.156 to +0.194 | no clear difference |
| leather | 1.000 | 1.000 | +0.000 | +0.000 to +0.000 | +0.000 to +0.000 | no clear difference |
| tile | 0.981 | 0.983 | +0.002 | -0.003 to +0.007 | -0.025 to +0.030 | no clear difference |
| wood | 0.960 | 0.957 | -0.003 | -0.010 to +0.002 | -0.060 to +0.052 | no clear difference |
| *Objects* | | | | | | |
| bottle | 0.978 | 0.988 | +0.010 | +0.000 to +0.033 | -0.032 to +0.062 | no clear difference |
| cable | 0.910 | 0.931 | +0.021 | +0.009 to +0.035 | -0.036 to +0.079 | 200 epochs better |
| capsule | 0.739 | 0.781 | +0.042 | +0.019 to +0.069 | -0.118 to +0.203 | 200 epochs better |
| hazelnut | 0.978 | 0.979 | +0.000 | -0.006 to +0.006 | -0.032 to +0.032 | no clear difference |
| metal_nut | 0.926 | 0.944 | +0.018 | +0.005 to +0.035 | -0.053 to +0.088 | 200 epochs better |
| pill | 0.792 | 0.822 | +0.030 | +0.006 to +0.056 | -0.073 to +0.131 | 200 epochs better |
| screw | 0.689 | 0.719 | +0.030 | -0.009 to +0.071 | -0.094 to +0.154 | no clear difference |
| toothbrush | 0.951 | 0.974 | +0.023 | -0.013 to +0.066 | -0.044 to +0.092 | no clear difference |
| transistor | 0.928 | 0.940 | +0.012 | -0.001 to +0.027 | -0.057 to +0.080 | no clear difference |
| zipper | 0.855 | 0.877 | +0.022 | +0.007 to +0.039 | -0.091 to +0.136 | 200 epochs better |
| **Mean** | 0.879 | 0.893 | +0.014 | +0.009 to +0.020 | -0.010 to +0.038 | 200 epochs better |

Verdicts: 100 epochs better: 1, 200 epochs better: 5, no clear difference: 9.
Median CI width: paired 0.030, unpaired 0.137.
