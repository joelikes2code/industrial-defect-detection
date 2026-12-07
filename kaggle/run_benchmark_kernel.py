"""Kaggle GPU job: the same experiments as notebooks/colab_benchmark.ipynb, chosen with RUN below.

The code is cloned from the public GitHub repo at REF (a pinned commit, so a run is reproducible and records exactly
what it ran); the MVTec AD dataset is attached as a Kaggle input (see kernel-metadata.json). Results land in
/kaggle/working/results, downloadable with `kaggle kernels output`.

Push and run (from the repo root):
    kaggle kernels push -p kaggle --accelerator NvidiaTeslaT4
"""
import subprocess
import sys
import time
from pathlib import Path

import torch

RUN = "benchmark"  # "followups" or "benchmark", as in the Colab notebook
REPO = "https://github.com/joelikes2code/industrial-defect-detection.git"
REF = "d641e1513c6c5d8b3725c486cf4922ba16f61044"  # conformal threshold + 200-epoch default
# The follow-up run used d77b6b3e5554076a6d59f1e53e10423abc3d1db6 (main after PR #3, --holdout and --epochs).

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
CODE = Path("/kaggle/tmp/idd")  # outside WORK, so the downloadable output is results only
OUT = WORK / "results"
SEEDS = ["0", "1", "2", "3", "4"]

if RUN == "followups":
    long = ["--categories", "grid", "screw", "capsule", "--epochs", "200"]
    JOBS = [(OUT / "epochs200", ["--method", "reconstruction", "--img-size", s, *long]) for s in ("256", "128")]
    JOBS += [(OUT / "holdout_split", ["--method", "reconstruction", "--img-size", s, "--holdout", "split"])
             for s in ("256", "128")]
elif RUN == "benchmark":
    # All defaults: 200 epochs, conformal threshold. PatchCore has no epochs, but it is rerun (minutes) because the
    # earlier runs did not save the calibration scores its threshold is set from.
    JOBS = [(OUT, ["--method", m, "--img-size", s])
            for m, s in [("reconstruction", "128"), ("patchcore", "128"), ("reconstruction", "256"),
                         ("patchcore", "256")]]
else:
    raise ValueError(f"RUN must be 'followups' or 'benchmark', not {RUN!r}")

# Kaggle has mounted datasets both as /kaggle/input/<slug> and /kaggle/input/datasets/<owner>/<slug>.
hits = sorted(INPUT.glob("**/bottle/train"))
if not hits:
    raise FileNotFoundError(f"MVTec AD (bottle/train) not found under {INPUT}")
data_root = hits[0].parent.parent

if not CODE.exists():
    CODE.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "-q", REPO, str(CODE)], check=True)
subprocess.run(["git", "checkout", "-q", REF], cwd=CODE, check=True)
print(f"code: {REPO} @ {REF}\ndata: {data_root}\nrun: {RUN}")

if not torch.cuda.is_available():
    raise SystemExit("No GPU attached: push with --accelerator NvidiaTeslaT4")
try:  # some Kaggle GPU types are not supported by every torch build; fail loudly instead of running for days on CPU
    torch.ones(2, device="cuda").sum().item()
except Exception as e:
    raise SystemExit(f"CUDA present but unusable ({e})") from e
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__)

for out, args in JOBS:
    t0 = time.time()
    print(f"== {' '.join(args)} -> {out} ==", flush=True)
    subprocess.run([sys.executable, "-m", "defect_detection.benchmark", "--data-root", str(data_root), *args,
                    "--seeds", *SEEDS, "--out", str(out), "--resume"], cwd=CODE, check=True)
    print(f"== done in {(time.time() - t0) / 60:.1f} min ==", flush=True)
