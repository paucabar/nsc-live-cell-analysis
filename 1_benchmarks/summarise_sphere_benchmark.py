"""Table 2: neurosphere segmentation benchmark, per method, on the 32 held-out test images (wells B4 and B6).

Per image, F1 is computed at IoU thresholds 0.50-0.90 (step 0.05); "mean F1" is the mean over thresholds and then
over images. F1 at IoU 0.5 and 0.75 are means over images. Also written: F1/precision/recall by threshold with a
95 % t-interval of the mean (n = 32 images), as plotted in Fig. 2.

Reads results/sphere__<method>.csv from <output_root>/benchmarks/ (made by the eval_* and classical_spheres.py
scripts), or the deposited copies in the data record (benchmarks/results/) for methods not rerun.

Run in the analysis env:  python -I summarise_sphere_benchmark.py
-> <output_root>/benchmarks/results/table2_sphere_benchmark.csv, sphere_f1_by_iou.csv
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir
from common import DEPOSITED, OUT, out

# key, Table 2 label (in the order of the table)
METHODS = [
    ("stardist_pretrained", "StarDist, pretrained (fluorescent nuclei)"),
    ("threshold", "Thresholding (texture + Otsu + watershed; tuned on training wells)"),
    ("stardist_he_pretrained", "StarDist, pretrained (H&E histology; grey image copied to three channels)"),
    ("pretrained", "Cellpose-SAM, pretrained"),
    ("pixel_classifier", "Pixel classifier (random forest, 3 classes; tuned on training wells)"),
    ("finetuned", "Cellpose-SAM, fine-tuned"),
    ("stardist_finetuned", "StarDist, fine-tuned"),
]


def load(method: str) -> pd.DataFrame:
    for folder in (OUT / "results", DEPOSITED / "results"):
        p = folder / f"sphere__{method}.csv"
        if p.exists():
            d = pd.read_csv(p)
            d["source"] = "rerun" if folder == OUT / "results" else "deposited"
            return d
    raise SystemExit(f"results for {method} not found (run the evaluation scripts first)")


d = pd.concat([load(m) for m, _ in METHODS])
d["iou"] = d["iou"].round(2)
assert d.groupby("model")["image"].nunique().eq(32).all(), "expected 32 test images per method"

rows = []
for m, label in METHODS:
    x = d[d["model"] == m]
    per_img = x.groupby("image")["f1"].mean()            # mean F1 over IoU 0.5-0.9, per image
    at = lambda t, c: x[x["iou"] == t][c].mean()         # noqa: E731
    rows.append({"method": label, "key": m, "source": x["source"].iloc[0], "mean_f1": per_img.mean(),
                 "f1_iou50": at(0.5, "f1"), "f1_iou75": at(0.75, "f1"),
                 "precision_iou50": at(0.5, "precision"), "recall_iou50": at(0.5, "recall"),
                 "precision_iou75": at(0.75, "precision"), "recall_iou75": at(0.75, "recall")})
table = pd.DataFrame(rows)
table.round(3).to_csv(out("results", "table2_sphere_benchmark.csv"), index=False)

g = d.groupby(["model", "iou"])
s = g[["f1", "precision", "recall"]].mean()
n = g["f1"].count()
half = stats.t.ppf(0.975, n - 1) * g["f1"].std() / np.sqrt(n)
s["f1_ci_lo"], s["f1_ci_hi"], s["n_images"] = s["f1"] - half, s["f1"] + half, n
pooled = g[["tp", "fp", "fn"]].sum()                    # micro-average, for reference only
s["f1_pooled"] = 2 * pooled["tp"] / (2 * pooled["tp"] + pooled["fp"] + pooled["fn"])
s.reset_index().round(4).to_csv(out("results", "sphere_f1_by_iou.csv"), index=False)

pd.set_option("display.width", 200)
print(table[["method", "source", "mean_f1", "f1_iou50", "f1_iou75"]].round(2).to_string(index=False))
