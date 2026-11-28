"""Benchmark: current vs fine-tuned neurosphere models on the 3 held-out movie crops, at both pixel sizes, plus
a no-regression check on the original sphere benchmark test set (32 images, 2.48 um/px).

Models (<models_root>/benchmark/, or retrained in <output_root>/benchmarks/models/models/):
  current  = bench_sphere            (original benchmark training split only)
  ft_native = bench_sphere_dens_native (+ 10 movie crops at 5.66 um/px)
  ft_up     = bench_sphere_dens_up     (+ 10 movie crops upsampled to 2.48 um/px)
Inference settings:
  native       : movie crop at 5.66 um/px, Cellpose defaults (min_size 15 px)
  native_min3  : as native, min_size 3 px (Cellpose otherwise discards spheres < ~25 um)
  native_diam  : movie crop at 5.66 um/px with diameter=13 -> Cellpose rescales internally by 30/13 = 2.3
                 (about the same factor as our upsampling)
  up           : crop upsampled to 2.48 um/px (default min_size)
Each prediction is scored against the ground truth at the same pixel size.
Metrics per image and IoU 0.50-0.90 (TP/FP/FN; at IoU >= 0.5 a match is unique, so max-IoU matching is exact),
plus recall of small (< 50 um) and large (>= 50 um) ground-truth spheres at IoU 0.5.

Output (<output_root>/benchmarks/density_movies/): holdout_eval.csv, oldtest_eval.csv, and prediction label images
in pred/<model>_<setting>/.

Run in the cpsam env:  python -I eval_holdout.py
"""
import csv
import glob
import os
import sys

import numpy as np
import tifffile
from cellpose import models

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 1_benchmarks (common)
from common import DENSITY, OUT as _OUT, cpsam_model, data_dir

OUT = str(_OUT / "density_movies")
PX_NATIVE = 4720 / 834
PX_UP = 2.48
THR = np.round(np.arange(0.5, 0.91, 0.05), 2)

MODEL_NAMES = {"current": "bench_sphere", "ft_native": "bench_sphere_dens_native", "ft_up": "bench_sphere_dens_up"}
SETTINGS = {  # name: (holdout folder, pixel size, eval kwargs)
    "native": ("holdout_native", PX_NATIVE, {}),
    "native_min3": ("holdout_native", PX_NATIVE, {"min_size": 3}),
    "native_diam": ("holdout_native", PX_NATIVE, {"diameter": 13}),
    "up": ("holdout_up", PX_UP, {}),
}


def iou_matrix(gt, pred):
    """IoU between every GT and predicted object (rows: GT 1..n, cols: pred 1..m)."""
    n, m = int(gt.max()), int(pred.max())
    inter = np.zeros((n + 1, m + 1))
    np.add.at(inter, (gt.ravel(), pred.ravel()), 1)
    a_gt = inter.sum(1, keepdims=True)
    a_pr = inter.sum(0, keepdims=True)
    iou = inter / np.maximum(a_gt + a_pr - inter, 1)
    return iou[1:, 1:], a_gt[1:, 0]


def score(gt, pred, px):
    gt = np.unique(gt, return_inverse=True)[1].reshape(gt.shape)  # relabel 1..n
    pred = np.unique(pred, return_inverse=True)[1].reshape(pred.shape)
    iou, a_gt = iou_matrix(gt, pred)
    n_gt, n_pr = iou.shape
    best = iou.max(1) if n_pr else np.zeros(n_gt)
    out = []
    for t in THR:
        tp = int(((iou > t) if t > 0.5 else (iou >= t)).any(1).sum()) if n_pr else 0
        out.append((t, tp, n_pr - tp, n_gt - tp))
    d = 2 * np.sqrt(a_gt * px * px / np.pi)
    small = d < 50
    rec_small = (best[small] >= 0.5).mean() if small.any() else np.nan
    rec_large = (best[~small] >= 0.5).mean() if (~small).any() else np.nan
    return out, n_gt, int(small.sum()), rec_small, rec_large


FIELDS = ["set", "model", "setting", "image", "iou", "tp", "fp", "fn", "n_gt", "n_gt_small", "precision", "recall",
          "f1", "recall_small_iou50", "recall_large_iou50"]


def run(model, files, px, kwargs, tag, set_name, rows):
    outdir = os.path.join(OUT, "pred", tag)
    os.makedirs(outdir, exist_ok=True)
    for f in files:
        img = tifffile.imread(f)
        gt = tifffile.imread(f.replace("_img.tif", "_masks.tif"))
        pred = model.eval(img, flow_threshold=0.4, cellprob_threshold=0.0, **kwargs)[0].astype(np.uint16)
        if set_name == "holdout":
            tifffile.imwrite(os.path.join(outdir, os.path.basename(f).replace("_img", "_pred")), pred)
        res, n_gt, n_small, rs, rl = score(gt, pred, px)
        for t, tp, fp, fn in res:
            rows.append({"set": set_name, "model": tag.split("@")[0], "setting": tag.split("@")[1],
                         "image": os.path.basename(f)[:-8], "iou": t, "tp": tp, "fp": fp, "fn": fn, "n_gt": n_gt,
                         "n_gt_small": n_small, "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
                         "f1": 2 * tp / max(2 * tp + fp + fn, 1), "recall_small_iou50": rs,
                         "recall_large_iou50": rl})
    sel = [r for r in rows if r["model"] == tag.split("@")[0] and r["setting"] == tag.split("@")[1]
           and r["set"] == set_name]
    print(f"{set_name:8s} {tag:22s} mean F1 {np.mean([r['f1'] for r in sel]):.3f}  "
          f"F1@0.5 {np.mean([r['f1'] for r in sel if r['iou'] == 0.5]):.3f}", flush=True)


def write(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows(rows)


os.makedirs(OUT, exist_ok=True)
hold_rows, old_rows = [], []
old_files = sorted(glob.glob(os.path.join(data_dir("sphere"), "test", "*_img.tif")))
for mname, mdir in MODEL_NAMES.items():
    model = models.CellposeModel(gpu=True, pretrained_model=cpsam_model(mdir))
    for sname, (folder, px, kw) in SETTINGS.items():
        _own = os.path.join(str(_OUT), "density_annotation", folder)
        files = sorted(glob.glob(os.path.join(_own if os.path.isdir(_own) else str(DENSITY / "annotation" / folder), "*_img.tif")))
        run(model, files, px, kw, f"{mname}@{sname}", "holdout", hold_rows)
    run(model, old_files, PX_UP, {}, f"{mname}@old", "oldtest", old_rows)
write(os.path.join(OUT, "holdout_eval.csv"), hold_rows)
write(os.path.join(OUT, "oldtest_eval.csv"), old_rows)


# Pooled scores (TP/FP/FN summed over the 3 held-out crops, then F1), as quoted in Subheading 2.2; the per-image
# means printed above weight each crop equally instead.
def pooled(rows, path):
    acc = {}
    for r in rows:
        k = (r["model"], r["setting"], round(float(r["iou"]), 2))
        a = acc.setdefault(k, [0, 0, 0])
        a[0] += int(r["tp"]); a[1] += int(r["fp"]); a[2] += int(r["fn"])
    out = []
    for (m, s) in sorted({k[:2] for k in acc}):
        f1 = {t: 2 * a[0] / max(2 * a[0] + a[1] + a[2], 1) for (mm, ss, t), a in acc.items() if (mm, ss) == (m, s)}
        out.append({"model": m, "setting": s, "pooled_f1_iou50": round(f1[0.5], 3),
                    "pooled_mean_f1_iou50_90": round(sum(f1.values()) / len(f1), 3)})
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(out[0]))
        w.writeheader()
        w.writerows(out)
    for o in out:
        print("pooled  %-10s %-12s F1@0.5 %.2f  mean F1 %.2f" % (o["model"], o["setting"], o["pooled_f1_iou50"],
                                                             o["pooled_mean_f1_iou50_90"]))


pooled(hold_rows, os.path.join(OUT, "holdout_eval_pooled.csv"))
