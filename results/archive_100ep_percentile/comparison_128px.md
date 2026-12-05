Image AUROC, PatchCore minus reconstruction, MVTec AD 128×128, seed-averaged. 95% intervals from 10000 stratified bootstrap resamples of the test images: paired (both methods on the same resample) and, for comparison, unpaired. The verdict uses the paired interval.

| Category | reconstruction | PatchCore | Difference | Paired 95% CI | Unpaired 95% CI | Verdict |
|---|---|---|---|---|---|---|
| *Textures* | | | | | | |
| carpet | 0.848 | 0.940 | +0.092 | +0.052 to +0.139 | +0.017 to +0.171 | PatchCore better |
| grid | 0.644 | 0.731 | +0.087 | -0.062 to +0.231 | -0.087 to +0.253 | no clear difference |
| leather | 1.000 | 1.000 | +0.000 | +0.000 to +0.000 | +0.000 to +0.000 | no clear difference |
| tile | 0.981 | 0.999 | +0.018 | +0.003 to +0.041 | +0.003 to +0.041 | PatchCore better |
| wood | 0.960 | 0.969 | +0.009 | -0.014 to +0.033 | -0.042 to +0.061 | no clear difference |
| *Objects* | | | | | | |
| bottle | 0.978 | 0.998 | +0.020 | -0.002 to +0.067 | -0.006 to +0.070 | no clear difference |
| cable | 0.910 | 0.991 | +0.081 | +0.044 to +0.126 | +0.040 to +0.129 | PatchCore better |
| capsule | 0.739 | 0.901 | +0.162 | +0.082 to +0.248 | +0.028 to +0.304 | PatchCore better |
| hazelnut | 0.978 | 0.991 | +0.013 | +0.001 to +0.031 | -0.012 to +0.042 | PatchCore better |
| metal_nut | 0.926 | 0.976 | +0.050 | +0.013 to +0.097 | -0.004 to +0.109 | PatchCore better |
| pill | 0.792 | 0.834 | +0.042 | -0.013 to +0.099 | -0.064 to +0.145 | no clear difference |
| screw | 0.689 | 0.843 | +0.154 | +0.063 to +0.249 | +0.049 to +0.261 | PatchCore better |
| toothbrush | 0.951 | 0.980 | +0.029 | -0.020 to +0.089 | -0.021 to +0.091 | no clear difference |
| transistor | 0.928 | 0.991 | +0.063 | +0.022 to +0.115 | +0.017 to +0.121 | PatchCore better |
| zipper | 0.855 | 0.950 | +0.095 | +0.051 to +0.144 | +0.006 to +0.194 | PatchCore better |
| **Mean** | 0.879 | 0.940 | +0.061 | +0.045 to +0.077 | +0.040 to +0.083 | PatchCore better |

Verdicts: PatchCore better: 9, no clear difference: 6.
Median CI width: paired 0.087, unpaired 0.112.
