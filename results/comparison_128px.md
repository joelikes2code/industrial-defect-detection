Image AUROC, PatchCore minus reconstruction, MVTec AD 128×128, seed-averaged. 95% intervals from 10000 stratified bootstrap resamples of the test images: paired (both methods on the same resample) and, for comparison, unpaired. The verdict uses the paired interval.

| Category | reconstruction | PatchCore | Difference | Paired 95% CI | Unpaired 95% CI | Verdict |
|---|---|---|---|---|---|---|
| *Textures* | | | | | | |
| carpet | 0.836 | 0.940 | +0.104 | +0.061 to +0.154 | +0.027 to +0.186 | PatchCore better |
| grid | 0.663 | 0.731 | +0.067 | -0.073 to +0.206 | -0.102 to +0.233 | no clear difference |
| leather | 1.000 | 1.000 | +0.000 | +0.000 to +0.000 | +0.000 to +0.000 | no clear difference |
| tile | 0.983 | 0.999 | +0.016 | +0.002 to +0.038 | +0.002 to +0.038 | PatchCore better |
| wood | 0.957 | 0.969 | +0.012 | -0.011 to +0.037 | -0.040 to +0.065 | no clear difference |
| *Objects* | | | | | | |
| bottle | 0.988 | 0.998 | +0.010 | -0.003 to +0.035 | -0.006 to +0.038 | no clear difference |
| cable | 0.931 | 0.991 | +0.060 | +0.028 to +0.099 | +0.024 to +0.102 | PatchCore better |
| capsule | 0.781 | 0.901 | +0.120 | +0.050 to +0.195 | -0.008 to +0.253 | PatchCore better |
| hazelnut | 0.979 | 0.991 | +0.013 | -0.001 to +0.032 | -0.013 to +0.041 | no clear difference |
| metal_nut | 0.944 | 0.976 | +0.032 | -0.003 to +0.077 | -0.017 to +0.087 | no clear difference |
| pill | 0.822 | 0.834 | +0.012 | -0.040 to +0.065 | -0.090 to +0.110 | no clear difference |
| screw | 0.719 | 0.843 | +0.124 | +0.041 to +0.210 | +0.023 to +0.225 | PatchCore better |
| toothbrush | 0.974 | 0.980 | +0.006 | -0.038 to +0.061 | -0.040 to +0.064 | no clear difference |
| transistor | 0.940 | 0.991 | +0.051 | +0.017 to +0.097 | +0.010 to +0.103 | PatchCore better |
| zipper | 0.877 | 0.950 | +0.073 | +0.037 to +0.113 | -0.010 to +0.165 | PatchCore better |
| **Mean** | 0.893 | 0.940 | +0.047 | +0.032 to +0.061 | +0.026 to +0.067 | PatchCore better |

Verdicts: PatchCore better: 7, no clear difference: 8.
Median CI width: paired 0.080, unpaired 0.104.
