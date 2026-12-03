"""Kaggle GPU job: run the full MVTec AD benchmark for the (method, img_size) pairs in JOBS.

Attached inputs (see kernel-metadata.json): the MVTec AD dataset and this repo's code, uploaded as a
private Kaggle dataset. Results land in /kaggle/working/results, downloadable with
`kaggle kernels output`.
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")


def find_one(pattern: str, what: str) -> Path:
    # Kaggle has mounted datasets both as /kaggle/input/<slug> and /kaggle/input/datasets/<owner>/<slug>.
    hits = sorted(INPUT.glob(pattern))
    if not hits:
        raise FileNotFoundError(f"Could not find {what} under {INPUT} (pattern {pattern}). Inputs: "
                                f"{[str(p) for p in INPUT.rglob('*') if p.is_dir()][:30]}")
    return hits[0]


# Kaggle may unpack the uploaded package flat (no defect_detection/ folder), so locate it by its files.
code_pkg = next((p.parent for p in sorted(INPUT.rglob("benchmark.py")) if (p.parent / "scoring.py").exists()), None)
if code_pkg is None:
    raise FileNotFoundError(f"defect_detection package (benchmark.py + scoring.py) not found under {INPUT}")
data_root = find_one("**/bottle/train", "MVTec AD (bottle/train)").parent.parent
shutil.copytree(code_pkg, WORK / "defect_detection", dirs_exist_ok=True)
print(f"code: {code_pkg}\ndata: {data_root}")

if torch.cuda.is_available():
    try:  # some Kaggle GPU types are not supported by every torch build; fail loudly rather than silently slow
        torch.ones(2, device="cuda").sum().item()
        print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__)
    except Exception as e:
        print(f"WARNING: CUDA present but unusable ({e}); falling back to CPU")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""  # inherited by the benchmark subprocesses
else:
    print("WARNING: no GPU attached; running on CPU")

# (method, img_size) pairs to run; edit before `kaggle kernels push`. Results land in results/<img_size>px/
# for the reconstruction model and in results/<method>_<img_size>px/ otherwise.
JOBS = [("reconstruction", 128), ("patchcore", 128), ("reconstruction", 256), ("patchcore", 256)]

for method, img_size in JOBS:
    t0 = time.time()
    subprocess.run([sys.executable, "-m", "defect_detection.benchmark", "--data-root", str(data_root),
                    "--method", method, "--img-size", str(img_size), "--seeds", "0", "1", "2", "3", "4",
                    "--out", str(WORK / "results")], cwd=WORK, check=True)
    print(f"== {method} {img_size}px done in {(time.time() - t0) / 60:.1f} min ==")

shutil.rmtree(WORK / "defect_detection")  # keep the downloadable output to results only
