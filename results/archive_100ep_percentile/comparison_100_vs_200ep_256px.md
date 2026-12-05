Image AUROC, 200 epochs minus 100 epochs, MVTec AD 256×256, seed-averaged. 95% intervals from 10000 stratified bootstrap resamples of the test images: paired (both methods on the same resample) and, for comparison, unpaired. The verdict uses the paired interval.

| Category | 100 epochs | 200 epochs | Difference | Paired 95% CI | Unpaired 95% CI | Verdict |
|---|---|---|---|---|---|---|
| *Textures* | | | | | | |
| carpet | 0.893 | 0.882 | -0.011 | -0.023 to -0.001 | -0.091 to +0.072 | 100 epochs better |
| grid | 0.672 | 0.659 | -0.012 | -0.054 to +0.028 | -0.192 to +0.167 | no clear difference |
| leather | 0.996 | 0.995 | -0.001 | -0.004 to +0.001 | -0.013 to +0.010 | no clear difference |
| tile | 0.886 | 0.892 | +0.006 | -0.008 to +0.021 | -0.075 to +0.088 | no clear difference |
| wood | 0.974 | 0.976 | +0.003 | -0.001 to +0.009 | -0.042 to +0.047 | no clear difference |
| *Objects* | | | | | | |
| bottle | 0.990 | 0.995 | +0.005 | +0.000 to +0.017 | -0.016 to +0.031 | no clear difference |
| cable | 0.789 | 0.755 | -0.034 | -0.067 to -0.003 | -0.135 to +0.067 | 100 epochs better |
| capsule | 0.712 | 0.781 | +0.069 | +0.037 to +0.106 | -0.098 to +0.238 | 200 epochs better |
| hazelnut | 0.974 | 0.960 | -0.015 | -0.027 to -0.005 | -0.062 to +0.028 | 100 epochs better |
| metal_nut | 0.927 | 0.930 | +0.003 | -0.028 to +0.027 | -0.066 to +0.070 | no clear difference |
| pill | 0.834 | 0.860 | +0.026 | +0.003 to +0.054 | -0.065 to +0.118 | 200 epochs better |
| screw | 0.625 | 0.702 | +0.078 | +0.014 to +0.143 | -0.053 to +0.207 | 200 epochs better |
| toothbrush | 0.893 | 0.903 | +0.010 | -0.040 to +0.066 | -0.116 to +0.134 | no clear difference |
| transistor | 0.780 | 0.806 | +0.026 | +0.003 to +0.051 | -0.103 to +0.156 | 200 epochs better |
| zipper | 0.829 | 0.866 | +0.037 | +0.013 to +0.065 | -0.078 to +0.154 | 200 epochs better |
| **Mean** | 0.852 | 0.864 | +0.013 | +0.005 to +0.021 | -0.014 to +0.040 | 200 epochs better |

Verdicts: 100 epochs better: 3, 200 epochs better: 5, no clear difference: 7.
Median CI width: paired 0.051, unpaired 0.183.
