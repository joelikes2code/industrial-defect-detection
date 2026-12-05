Label-free CutPaste score selection vs. the test set. Each seed's selector chose one of the four score methods from good validation images and their CutPaste twins; "best on test" is the method with the highest real test image AUROC for that seed (ties count for all tied methods). Regret = test AUROC lost against the test-best method. Made by `python -m defect_detection.selection` from the saved metrics.json files.

**Summary**

| Run | Categories | Seeds | Selector hit rate | Chance | Best fixed method | Hits where choice matters (spread ≥ 0.01) | Mean regret: selector / fixed default / random | Tie-decided picks |
|---|---|---|---|---|---|---|---|---|
| `results/128px` | 15 | 75 | **48%** (36) | 34% | std-topk 52% | 7/15 | 0.0020 / 0.0030 / 0.0028 | 42/75 |
| `results/256px` | 15 | 75 | **69%** (52) | 33% | raw-topk 60% | 39/54 | 0.0027 / 0.0202 / 0.0109 | 23/75 |
| `results/archive_100ep_percentile/128px` | 15 | 75 | **51%** (38) | 34% | std-topk 53% | 4/13 | 0.0021 / 0.0038 / 0.0032 | 35/75 |
| `results/archive_100ep_percentile/256px` | 15 | 75 | **59%** (44) | 29% | std-topk 55% | 31/57 | 0.0032 / 0.0164 / 0.0099 | 24/75 |
| `results/holdout_split/128px` | 15 | 75 | **39%** (29) | 35% | std-topk 53% | 6/12 | 0.0025 / 0.0038 / 0.0032 | 52/75 |
| `results/holdout_split/256px` | 15 | 75 | **49%** (37) | 29% | std-topk 55% | 27/55 | 0.0052 / 0.0165 / 0.0099 | 36/75 |
| `results/epochs200/128px` | 3 | 15 | **40%** (6) | 25% | raw-topk 40% | 1/6 | 0.0046 / 0.0042 / 0.0040 | 8/15 |
| `results/epochs200/256px` | 3 | 15 | **60%** (9) | 25% | std-topk 87% | 9/13 | 0.0025 / 0.0339 / 0.0188 | 0/15 |

Chance = expected hit rate of a random pick. Best fixed method = the single method that, always chosen, would hit most often (it is chosen with hindsight, so it is an upper reference, not a label-free alternative). Tie-decided = the top synthetic AUROCs were exactly equal, so the selector's tie-break, not the data, made the pick. Seeds of one category share a test set, so the pooled hit rate is not from independent trials.

**Per category, `results/128px`**

`results/128px` (128 px, 200 epochs, fixed default `std_smoothmax`):

| Category | Selector picked | Best on test | Hits | Tie-decided | Spread (best − worst) | Regret, selector | Regret, fixed default |
|---|---|---|---|---|---|---|---|
| *Textures* | | | | | | | |
| carpet | std-topk 5 | std-topk 3, std-smax 2 | 3/5 | 0/5 | 0.013 | 0.001 | 0.002 |
| grid | std-topk 5 | raw-topk 3, raw-smax 1, std-smax 1 | 0/5 | 0/5 | 0.014 | 0.010 | 0.007 |
| leather | raw-topk 3, std-smax 1, std-topk 1 | raw-topk 5, raw-smax 5, std-topk 5, std-smax 5 | 5/5 | 2/5 | 0.000 | 0.000 | 0.000 |
| tile | std-topk 4, std-smax 1 | std-topk 5 | 4/5 | 0/5 | 0.011 | 0.000 | 0.001 |
| wood | std-topk 4, std-smax 1 | raw-smax 2, std-topk 2, raw-topk 1 | 2/5 | 1/5 | 0.003 | 0.001 | 0.002 |
| *All textures* | std-topk 19, raw-topk 3, std-smax 3 | std-topk 15, raw-topk 9, std-smax 8, raw-smax 8 | 14/25 | 3/25 | 0.008 | 0.002 | 0.003 |
| *Objects* | | | | | | | |
| bottle | std-smax 5 | std-topk 5, raw-topk 2 | 0/5 | 5/5 | 0.003 | 0.001 | 0.001 |
| cable | std-smax 3, raw-topk 2 | raw-topk 3, std-topk 3 | 2/5 | 4/5 | 0.006 | 0.002 | 0.005 |
| capsule | std-smax 5 | std-smax 4, raw-smax 1 | 4/5 | 5/5 | 0.005 | 0.000 | 0.000 |
| hazelnut | raw-topk 3, raw-smax 1, std-topk 1 | std-topk 3, raw-topk 2 | 2/5 | 1/5 | 0.006 | 0.002 | 0.004 |
| metal_nut | std-smax 5 | std-smax 3, std-topk 1, raw-smax 1, raw-topk 1 | 3/5 | 5/5 | 0.003 | 0.001 | 0.001 |
| pill | std-smax 4, raw-topk 1 | std-topk 3, raw-topk 2, std-smax 1 | 1/5 | 5/5 | 0.004 | 0.002 | 0.003 |
| screw | std-smax 3, std-topk 2 | std-topk 3, raw-topk 2 | 2/5 | 3/5 | 0.006 | 0.004 | 0.006 |
| toothbrush | std-smax 4, raw-smax 1 | std-topk 4, raw-topk 3, std-smax 3, raw-smax 2 | 3/5 | 4/5 | 0.006 | 0.002 | 0.002 |
| transistor | raw-topk 3, std-smax 2 | raw-topk 4, raw-smax 1 | 2/5 | 3/5 | 0.009 | 0.005 | 0.009 |
| zipper | std-smax 2, raw-topk 2, std-topk 1 | raw-topk 4, std-topk 2 | 3/5 | 4/5 | 0.002 | 0.001 | 0.002 |
| *All objects* | std-smax 33, raw-topk 11, std-topk 4, raw-smax 2 | std-topk 24, raw-topk 23, std-smax 11, raw-smax 5 | 22/50 | 39/50 | 0.005 | 0.002 | 0.003 |
| **All** | std-smax 36, std-topk 23, raw-topk 14, raw-smax 2 | std-topk 39, raw-topk 32, std-smax 19, raw-smax 13 | 36/75 | 42/75 | 0.006 | 0.002 | 0.003 |

**Per category, `results/256px`**

`results/256px` (256 px, 200 epochs, fixed default `std_smoothmax`):

| Category | Selector picked | Best on test | Hits | Tie-decided | Spread (best − worst) | Regret, selector | Regret, fixed default |
|---|---|---|---|---|---|---|---|
| *Textures* | | | | | | | |
| carpet | std-topk 5 | std-topk 5 | 5/5 | 0/5 | 0.026 | 0.000 | 0.017 |
| grid | raw-topk 3, std-topk 2 | std-topk 5 | 2/5 | 1/5 | 0.055 | 0.004 | 0.055 |
| leather | std-topk 4, raw-topk 1 | std-topk 5, raw-topk 2 | 5/5 | 0/5 | 0.005 | 0.000 | 0.003 |
| tile | std-topk 5 | std-topk 5 | 5/5 | 0/5 | 0.026 | 0.000 | 0.017 |
| wood | raw-topk 3, std-smax 1, std-topk 1 | raw-topk 5, std-topk 5 | 4/5 | 2/5 | 0.006 | 0.001 | 0.005 |
| *All textures* | std-topk 17, raw-topk 7, std-smax 1 | std-topk 25, raw-topk 7 | 21/25 | 3/25 | 0.024 | 0.001 | 0.019 |
| *Objects* | | | | | | | |
| bottle | std-smax 4, raw-topk 1 | raw-topk 5, std-topk 5, raw-smax 4, std-smax 4 | 4/5 | 5/5 | 0.000 | 0.000 | 0.000 |
| cable | raw-topk 5 | raw-topk 4, raw-smax 1 | 4/5 | 0/5 | 0.035 | 0.001 | 0.034 |
| capsule | std-topk 5 | std-topk 5 | 5/5 | 0/5 | 0.039 | 0.000 | 0.033 |
| hazelnut | std-topk 2, raw-topk 2, raw-smax 1 | raw-topk 5 | 2/5 | 0/5 | 0.029 | 0.005 | 0.029 |
| metal_nut | std-smax 4, raw-topk 1 | raw-topk 5 | 1/5 | 5/5 | 0.014 | 0.012 | 0.014 |
| pill | raw-topk 4, std-smax 1 | raw-topk 5 | 4/5 | 5/5 | 0.025 | 0.005 | 0.025 |
| screw | raw-topk 4, std-topk 1 | std-topk 3, raw-topk 1, raw-smax 1 | 2/5 | 0/5 | 0.017 | 0.003 | 0.014 |
| toothbrush | std-smax 4, raw-topk 1 | raw-smax 3, std-topk 3, raw-topk 3 | 0/5 | 4/5 | 0.009 | 0.008 | 0.008 |
| transistor | raw-topk 4, std-topk 1 | raw-topk 5 | 4/5 | 0/5 | 0.027 | 0.001 | 0.027 |
| zipper | raw-topk 5 | raw-topk 5 | 5/5 | 1/5 | 0.021 | 0.000 | 0.021 |
| *All objects* | raw-topk 27, std-smax 13, std-topk 9, raw-smax 1 | raw-topk 38, std-topk 16, raw-smax 9, std-smax 4 | 31/50 | 20/50 | 0.022 | 0.004 | 0.021 |
| **All** | raw-topk 34, std-topk 26, std-smax 14, raw-smax 1 | raw-topk 45, std-topk 41, raw-smax 9, std-smax 4 | 52/75 | 23/75 | 0.022 | 0.003 | 0.020 |
