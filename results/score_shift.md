# Validation/test score shift and the conformal threshold

Good test images vs. the good calibration images (held out from the training folder) that set the conformal threshold (target FPR 5%). Mean over seeds unless noted. Made by `python -m defect_detection.shift` from the saved metrics.json files; definitions in the module docstring.

**Summary**

| Run | Expected FPR | Mean FPR | Shifted categories (shift AUC ≥ 0.6, p < 0.05) | Mean FPR without them | Over 5% FPR, by verdict | Mean FPR, recalibrated | Recall → recalibrated |
|---|---|---|---|---|---|---|---|
| Reconstruction 128 | 0.044 | 0.092 | carpet, leather, zipper | 0.058 | shift: carpet, leather, zipper; noise: grid, wood, cable, metal_nut, screw; small n: toothbrush | 0.064 | 0.657 → 0.645 |
| Reconstruction 256 | 0.044 | 0.074 | carpet, leather | 0.078 | shift: carpet; noise: wood, metal_nut, screw, zipper; tail outliers: hazelnut; small n: toothbrush | 0.065 | 0.592 → 0.582 |
| PatchCore 128 | 0.044 | 0.089 | carpet, leather, wood, zipper | 0.044 | shift: carpet, leather, wood, zipper; noise: grid, capsule, metal_nut; small n: toothbrush | 0.065 | 0.785 → 0.781 |
| PatchCore 256 | 0.044 | 0.098 | carpet, leather, metal_nut, zipper | 0.074 | shift: carpet, leather, metal_nut, zipper; noise: grid, wood, bottle, screw, transistor; small n: toothbrush | 0.073 | 0.893 → 0.877 |

Verdicts: *shift* = good test images score higher than calibration images in bulk (shift AUC ≥ 0.6, median one-sided Mann-Whitney p < 0.05) and FPR is over 5%; *shift, tail ok* = the same bulk shift, but the threshold still holds; *tail outliers* = no bulk shift, but the FPR is higher than exchangeability allows (median permutation p < 0.05); *small n* = fewer than 19 calibration images, so the threshold is the largest calibration score; *noise* = FPR over target but within what exchangeability allows for these sample sizes; *ok* = at or under target.

Recalibrated = half of the good test images join the calibration set, FPR measured on the other half, 200 random halves. It uses test images, so it is a diagnostic of what calibrating on production-line images would give, not a benchmark number.

**Reconstruction 128** (`results/128px`)

| Category | n cal / good test | Shift AUC | Shift p | Good median at cal quantile | Expected FPR | FPR | FPR p | Flagged good imgs | FPR → recalibrated | Recall → recalibrated | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| carpet | 56 / 28 | 0.67 | 0.006 | 0.74 | 0.035 | 0.079 | 0.249 | 2 | 0.079 → 0.080 | 0.715 → 0.709 | **shift** |
| grid | 52 / 21 | 0.49 | 0.640 | 0.41 | 0.038 | 0.067 | 0.503 | 1 | 0.067 → 0.072 | 0.165 → 0.181 | noise |
| leather | 49 / 32 | 0.94 | 1e-11 | 0.96 | 0.040 | 0.481 | 5e-04 | 9 | 0.481 → 0.149 | 1.000 → 1.000 | **shift** |
| tile | 46 / 33 | 0.45 | 0.743 | 0.42 | 0.043 | 0.024 | 0.672 | 1 | 0.024 → 0.030 | 0.893 → 0.905 | ok |
| wood | 49 / 19 | 0.57 | 0.191 | 0.59 | 0.040 | 0.116 | 0.178 | 2 | 0.116 → 0.086 | 0.840 → 0.814 | noise |
| bottle | 41 / 20 | 0.58 | 0.102 | 0.69 | 0.048 | 0.050 | 0.554 | 1 | 0.050 → 0.049 | 0.870 → 0.860 | ok |
| cable | 44 / 58 | 0.51 | 0.448 | 0.49 | 0.044 | 0.072 | 0.281 | 3 | 0.072 → 0.059 | 0.746 → 0.701 | noise |
| capsule | 43 / 23 | 0.46 | 0.705 | 0.46 | 0.045 | 0.043 | 0.570 | 1 | 0.043 → 0.040 | 0.209 → 0.190 | ok |
| hazelnut | 78 / 40 | 0.47 | 0.593 | 0.49 | 0.038 | 0.020 | 0.717 | 0 | 0.020 → 0.023 | 0.849 → 0.874 | ok |
| metal_nut | 44 / 22 | 0.62 | 0.058 | 0.65 | 0.044 | 0.118 | 0.113 | 2 | 0.118 → 0.097 | 0.828 → 0.780 | noise |
| pill | 53 / 26 | 0.52 | 0.348 | 0.51 | 0.037 | 0.000 | 1.000 | 0 | 0.000 → 0.007 | 0.363 → 0.411 | ok |
| screw | 64 / 41 | 0.47 | 0.754 | 0.42 | 0.046 | 0.063 | 0.503 | 2 | 0.063 → 0.064 | 0.225 → 0.210 | noise |
| toothbrush | 12 / 12 | 0.51 | 0.443 | 0.52 | 0.077 | 0.083 | 0.492 | 0 | 0.083 → 0.062 | 0.867 → 0.863 | small n |
| transistor | 42 / 60 | 0.43 | 0.772 | 0.40 | 0.047 | 0.043 | 0.464 | 1 | 0.043 → 0.038 | 0.665 → 0.643 | ok |
| zipper | 48 / 32 | 0.63 | 0.041 | 0.68 | 0.041 | 0.113 | 0.085 | 3 | 0.113 → 0.103 | 0.617 → 0.536 | **shift** |

Good test images flagged in ≥ 4 of 5 seeds, `test/good/`: carpet (014.png, 019.png); grid (004.png); leather (005.png, 011.png, 013.png, 015.png, 019.png, 020.png, 024.png, 025.png, 029.png); wood (016.png, 017.png); cable (013.png, 019.png, 041.png); metal_nut (005.png, 007.png); screw (014.png, 025.png); zipper (021.png, 022.png, 027.png).

**Reconstruction 256** (`results/256px`)

| Category | n cal / good test | Shift AUC | Shift p | Good median at cal quantile | Expected FPR | FPR | FPR p | Flagged good imgs | FPR → recalibrated | Recall → recalibrated | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| carpet | 56 / 28 | 0.72 | 8e-04 | 0.79 | 0.035 | 0.100 | 0.250 | 2 | 0.100 → 0.099 | 0.775 → 0.773 | **shift** |
| grid | 52 / 21 | 0.49 | 0.706 | 0.51 | 0.038 | 0.048 | 0.501 | 1 | 0.048 → 0.049 | 0.137 → 0.150 | ok |
| leather | 49 / 32 | 0.75 | 2e-04 | 0.78 | 0.040 | 0.000 | 1.000 | 0 | 0.000 → 0.023 | 0.974 → 0.974 | shift, tail ok |
| tile | 46 / 33 | 0.53 | 0.462 | 0.58 | 0.043 | 0.030 | 0.658 | 1 | 0.030 → 0.038 | 0.571 → 0.604 | ok |
| wood | 49 / 19 | 0.40 | 0.910 | 0.29 | 0.040 | 0.095 | 0.203 | 1 | 0.095 → 0.083 | 0.947 → 0.936 | noise |
| bottle | 41 / 20 | 0.56 | 0.172 | 0.62 | 0.048 | 0.030 | 0.549 | 0 | 0.030 → 0.029 | 0.914 → 0.907 | ok |
| cable | 44 / 58 | 0.53 | 0.242 | 0.50 | 0.044 | 0.021 | 0.825 | 0 | 0.021 → 0.031 | 0.376 → 0.388 | ok |
| capsule | 43 / 23 | 0.51 | 0.505 | 0.46 | 0.045 | 0.000 | 1.000 | 0 | 0.000 → 0.000 | 0.053 → 0.053 | ok |
| hazelnut | 78 / 40 | 0.59 | 0.071 | 0.54 | 0.038 | 0.225 | 0.002 | 8 | 0.225 → 0.154 | 0.951 → 0.917 | **tail outliers** |
| metal_nut | 44 / 22 | 0.60 | 0.114 | 0.70 | 0.044 | 0.145 | 0.097 | 3 | 0.145 → 0.126 | 0.862 → 0.814 | noise |
| pill | 53 / 26 | 0.46 | 0.750 | 0.45 | 0.037 | 0.000 | 1.000 | 0 | 0.000 → 0.006 | 0.333 → 0.374 | ok |
| screw | 64 / 41 | 0.53 | 0.252 | 0.51 | 0.046 | 0.078 | 0.482 | 2 | 0.078 → 0.066 | 0.208 → 0.187 | noise |
| toothbrush | 12 / 12 | 0.48 | 0.535 | 0.37 | 0.077 | 0.200 | 0.230 | 2 | 0.200 → 0.133 | 0.820 → 0.747 | small n |
| transistor | 42 / 60 | 0.53 | 0.366 | 0.57 | 0.047 | 0.043 | 0.461 | 2 | 0.043 → 0.043 | 0.395 → 0.383 | ok |
| zipper | 48 / 32 | 0.59 | 0.087 | 0.65 | 0.041 | 0.094 | 0.169 | 2 | 0.094 → 0.090 | 0.563 → 0.515 | noise |

Good test images flagged in ≥ 4 of 5 seeds, `test/good/`: carpet (019.png, 022.png); wood (018.png); hazelnut (001.png, 002.png, 007.png, 010.png, 011.png, 017.png, 018.png, 022.png); metal_nut (000.png, 006.png, 007.png); screw (014.png, 025.png); toothbrush (006.png, 007.png); zipper (021.png, 022.png).

**PatchCore 128** (`results/patchcore_128px`)

| Category | n cal / good test | Shift AUC | Shift p | Good median at cal quantile | Expected FPR | FPR | FPR p | Flagged good imgs | FPR → recalibrated | Recall → recalibrated | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| carpet | 56 / 28 | 0.64 | 0.026 | 0.68 | 0.035 | 0.264 | 1e-03 | 6 | 0.264 → 0.143 | 0.897 → 0.872 | **shift** |
| grid | 52 / 21 | 0.53 | 0.364 | 0.49 | 0.038 | 0.057 | 0.500 | 0 | 0.057 → 0.074 | 0.302 → 0.310 | noise |
| leather | 49 / 32 | 0.91 | 8e-11 | 0.93 | 0.040 | 0.275 | 1e-03 | 5 | 0.275 → 0.137 | 1.000 → 1.000 | **shift** |
| tile | 46 / 33 | 0.52 | 0.381 | 0.57 | 0.043 | 0.018 | 0.669 | 0 | 0.018 → 0.018 | 0.986 → 0.986 | ok |
| wood | 49 / 19 | 0.69 | 0.009 | 0.78 | 0.040 | 0.200 | 0.020 | 3 | 0.200 → 0.115 | 0.933 → 0.870 | **shift** |
| bottle | 41 / 20 | 0.59 | 0.153 | 0.63 | 0.048 | 0.040 | 0.556 | 0 | 0.040 → 0.032 | 0.975 → 0.975 | ok |
| cable | 44 / 58 | 0.50 | 0.445 | 0.50 | 0.044 | 0.028 | 0.797 | 1 | 0.028 → 0.027 | 0.933 → 0.935 | ok |
| capsule | 43 / 23 | 0.49 | 0.601 | 0.36 | 0.045 | 0.052 | 0.564 | 0 | 0.052 → 0.041 | 0.431 → 0.382 | noise |
| hazelnut | 78 / 40 | 0.40 | 0.981 | 0.39 | 0.038 | 0.010 | 1.000 | 0 | 0.010 → 0.023 | 0.911 → 0.928 | ok |
| metal_nut | 44 / 22 | 0.60 | 0.082 | 0.75 | 0.044 | 0.064 | 0.568 | 1 | 0.064 → 0.050 | 0.953 → 0.940 | noise |
| pill | 53 / 26 | 0.49 | 0.515 | 0.50 | 0.037 | 0.038 | 0.544 | 1 | 0.038 → 0.048 | 0.443 → 0.479 | ok |
| screw | 64 / 41 | 0.58 | 0.097 | 0.61 | 0.046 | 0.034 | 0.774 | 0 | 0.034 → 0.045 | 0.370 → 0.385 | ok |
| toothbrush | 12 / 12 | 0.52 | 0.443 | 0.58 | 0.077 | 0.133 | 0.494 | 0 | 0.133 → 0.087 | 0.947 → 0.920 | small n |
| transistor | 42 / 60 | 0.49 | 0.569 | 0.53 | 0.047 | 0.007 | 1.000 | 0 | 0.007 → 0.025 | 0.820 → 0.893 | ok |
| zipper | 48 / 32 | 0.64 | 0.023 | 0.65 | 0.041 | 0.113 | 0.160 | 3 | 0.113 → 0.107 | 0.876 → 0.846 | **shift** |

Good test images flagged in ≥ 4 of 5 seeds, `test/good/`: carpet (002.png, 004.png, 007.png, 008.png, 014.png, 015.png); leather (005.png, 012.png, 013.png, 024.png, 025.png); wood (014.png, 016.png, 017.png); metal_nut (016.png); zipper (021.png, 022.png, 027.png).

**PatchCore 256** (`results/patchcore_256px`)

| Category | n cal / good test | Shift AUC | Shift p | Good median at cal quantile | Expected FPR | FPR | FPR p | Flagged good imgs | FPR → recalibrated | Recall → recalibrated | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| carpet | 56 / 28 | 0.76 | 3e-05 | 0.88 | 0.035 | 0.329 | 5e-04 | 8 | 0.329 → 0.172 | 0.982 → 0.968 | **shift** |
| grid | 52 / 21 | 0.50 | 0.512 | 0.48 | 0.038 | 0.067 | 0.482 | 1 | 0.067 → 0.062 | 0.902 → 0.904 | noise |
| leather | 49 / 32 | 0.88 | 2e-09 | 0.92 | 0.040 | 0.150 | 0.081 | 3 | 0.150 → 0.126 | 1.000 → 1.000 | **shift** |
| tile | 46 / 33 | 0.56 | 0.226 | 0.61 | 0.043 | 0.036 | 0.659 | 0 | 0.036 → 0.047 | 0.914 → 0.938 | ok |
| wood | 49 / 19 | 0.63 | 0.076 | 0.76 | 0.040 | 0.179 | 0.059 | 3 | 0.179 → 0.117 | 0.987 → 0.966 | noise |
| bottle | 41 / 20 | 0.57 | 0.172 | 0.64 | 0.048 | 0.060 | 0.544 | 1 | 0.060 → 0.050 | 1.000 → 1.000 | noise |
| cable | 44 / 58 | 0.47 | 0.654 | 0.44 | 0.044 | 0.024 | 0.827 | 0 | 0.024 → 0.032 | 0.824 → 0.850 | ok |
| capsule | 43 / 23 | 0.46 | 0.728 | 0.48 | 0.045 | 0.026 | 1.000 | 0 | 0.026 → 0.022 | 0.626 → 0.607 | ok |
| hazelnut | 78 / 40 | 0.35 | 0.994 | 0.32 | 0.038 | 0.005 | 1.000 | 0 | 0.005 → 0.010 | 0.989 → 0.989 | ok |
| metal_nut | 44 / 22 | 0.62 | 0.048 | 0.67 | 0.044 | 0.091 | 0.257 | 1 | 0.091 → 0.076 | 0.987 → 0.985 | **shift** |
| pill | 53 / 26 | 0.51 | 0.605 | 0.49 | 0.037 | 0.000 | 1.000 | 0 | 0.000 → 0.023 | 0.562 → 0.639 | ok |
| screw | 64 / 41 | 0.53 | 0.242 | 0.52 | 0.046 | 0.078 | 0.291 | 1 | 0.078 → 0.069 | 0.714 → 0.694 | noise |
| toothbrush | 12 / 12 | 0.58 | 0.156 | 0.50 | 0.077 | 0.267 | 0.111 | 3 | 0.267 → 0.145 | 0.980 → 0.721 | small n |
| transistor | 42 / 60 | 0.56 | 0.138 | 0.60 | 0.047 | 0.070 | 0.452 | 3 | 0.070 → 0.051 | 0.955 → 0.925 | noise |
| zipper | 48 / 32 | 0.67 | 0.005 | 0.73 | 0.041 | 0.087 | 0.176 | 2 | 0.087 → 0.087 | 0.975 → 0.973 | **shift** |

Good test images flagged in ≥ 4 of 5 seeds, `test/good/`: carpet (006.png, 009.png, 012.png, 014.png, 015.png, 019.png, 022.png, 023.png); grid (018.png); leather (002.png, 013.png, 030.png); wood (009.png, 016.png, 017.png); bottle (001.png); metal_nut (016.png); screw (005.png); toothbrush (005.png, 006.png, 007.png); transistor (014.png, 044.png, 058.png); zipper (021.png, 022.png).
