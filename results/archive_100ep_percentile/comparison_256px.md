Image AUROC, PatchCore minus reconstruction, MVTec AD 256×256, seed-averaged. 95% intervals from 10000 stratified bootstrap resamples of the test images: paired (both methods on the same resample) and, for comparison, unpaired. The verdict uses the paired interval.

| Category | reconstruction | PatchCore | Difference | Paired 95% CI | Unpaired 95% CI | Verdict |
|---|---|---|---|---|---|---|
| *Textures* | | | | | | |
| carpet | 0.893 | 0.983 | +0.090 | +0.044 to +0.145 | +0.035 to +0.153 | PatchCore better |
| grid | 0.672 | 0.971 | +0.300 | +0.181 to +0.427 | +0.172 to +0.436 | PatchCore better |
| leather | 0.996 | 1.000 | +0.004 | +0.000 to +0.013 | +0.000 to +0.013 | no clear difference |
| tile | 0.886 | 0.994 | +0.108 | +0.057 to +0.168 | +0.054 to +0.172 | PatchCore better |
| wood | 0.974 | 0.991 | +0.017 | -0.005 to +0.045 | -0.015 to +0.056 | no clear difference |
| *Objects* | | | | | | |
| bottle | 0.990 | 1.000 | +0.010 | +0.000 to +0.035 | +0.000 to +0.035 | no clear difference |
| cable | 0.789 | 0.983 | +0.194 | +0.131 to +0.263 | +0.127 to +0.267 | PatchCore better |
| capsule | 0.712 | 0.976 | +0.264 | +0.151 to +0.385 | +0.141 to +0.395 | PatchCore better |
| hazelnut | 0.974 | 1.000 | +0.025 | +0.005 to +0.055 | +0.005 to +0.055 | PatchCore better |
| metal_nut | 0.927 | 0.998 | +0.071 | +0.031 to +0.122 | +0.029 to +0.123 | PatchCore better |
| pill | 0.834 | 0.936 | +0.102 | +0.039 to +0.167 | +0.028 to +0.181 | PatchCore better |
| screw | 0.625 | 0.944 | +0.320 | +0.224 to +0.420 | +0.214 to +0.427 | PatchCore better |
| toothbrush | 0.893 | 0.936 | +0.042 | -0.049 to +0.142 | -0.082 to +0.163 | no clear difference |
| transistor | 0.780 | 0.986 | +0.205 | +0.123 to +0.299 | +0.116 to +0.308 | PatchCore better |
| zipper | 0.829 | 0.957 | +0.127 | +0.075 to +0.188 | +0.029 to +0.228 | PatchCore better |
| **Mean** | 0.852 | 0.977 | +0.125 | +0.108 to +0.144 | +0.104 to +0.146 | PatchCore better |

Verdicts: PatchCore better: 11, no clear difference: 4.
Median CI width: paired 0.113, unpaired 0.140.
