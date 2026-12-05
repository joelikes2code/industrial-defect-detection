Image AUROC, PatchCore minus reconstruction, MVTec AD 256×256, seed-averaged. 95% intervals from 10000 stratified bootstrap resamples of the test images: paired (both methods on the same resample) and, for comparison, unpaired. The verdict uses the paired interval.

| Category | reconstruction | PatchCore | Difference | Paired 95% CI | Unpaired 95% CI | Verdict |
|---|---|---|---|---|---|---|
| *Textures* | | | | | | |
| carpet | 0.882 | 0.983 | +0.101 | +0.054 to +0.158 | +0.043 to +0.166 | PatchCore better |
| grid | 0.659 | 0.971 | +0.312 | +0.198 to +0.435 | +0.187 to +0.445 | PatchCore better |
| leather | 0.995 | 1.000 | +0.005 | +0.000 to +0.016 | +0.000 to +0.016 | no clear difference |
| tile | 0.892 | 0.993 | +0.101 | +0.053 to +0.159 | +0.050 to +0.162 | PatchCore better |
| wood | 0.976 | 0.991 | +0.014 | -0.005 to +0.040 | -0.016 to +0.050 | no clear difference |
| *Objects* | | | | | | |
| bottle | 0.995 | 1.000 | +0.005 | +0.000 to +0.020 | +0.000 to +0.020 | no clear difference |
| cable | 0.755 | 0.983 | +0.228 | +0.161 to +0.302 | +0.156 to +0.306 | PatchCore better |
| capsule | 0.781 | 0.976 | +0.195 | +0.103 to +0.297 | +0.091 to +0.310 | PatchCore better |
| hazelnut | 0.960 | 1.000 | +0.040 | +0.011 to +0.080 | +0.011 to +0.080 | PatchCore better |
| metal_nut | 0.930 | 0.998 | +0.068 | +0.025 to +0.122 | +0.024 to +0.123 | PatchCore better |
| pill | 0.860 | 0.936 | +0.076 | +0.018 to +0.138 | +0.007 to +0.151 | PatchCore better |
| screw | 0.702 | 0.944 | +0.242 | +0.161 to +0.327 | +0.153 to +0.334 | PatchCore better |
| toothbrush | 0.903 | 0.936 | +0.032 | -0.025 to +0.100 | -0.091 to +0.150 | no clear difference |
| transistor | 0.806 | 0.986 | +0.180 | +0.103 to +0.268 | +0.097 to +0.278 | PatchCore better |
| zipper | 0.866 | 0.957 | +0.090 | +0.048 to +0.141 | -0.001 to +0.187 | PatchCore better |
| **Mean** | 0.864 | 0.977 | +0.113 | +0.097 to +0.130 | +0.093 to +0.133 | PatchCore better |

Verdicts: PatchCore better: 11, no clear difference: 4.
Median CI width: paired 0.106, unpaired 0.144.
