"""Evaluate pretrained and fine-tuned Cellpose-SAM on held-out FOVs of one dataset.

Per image and IoU threshold (0.50-0.90): TP/FP/FN via cellpose.metrics (Hungarian matching).
Predicted masks are saved for figure panels. Usage: eval_cpsam.py <dataset> [pretrained|finetuned ...]
"""
import os, glob, sys
import numpy as np, tifffile
from cellpose import models, metrics
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir
from common import cpsam_model, data_dir, out, row, write_rows

THR = np.round(np.arange(0.5, 0.91, 0.05), 2)
ds = sys.argv[1]
which = sys.argv[2:] or ["pretrained", "finetuned"]
files = sorted(glob.glob(os.path.join(data_dir(ds), "test", "*_img.tif")))
for tag in which:
    path = None if tag == "pretrained" else cpsam_model(f"bench_{ds}")
    model = models.CellposeModel(gpu=True, pretrained_model=path) if path else models.CellposeModel(gpu=True)
    outdir = out("predictions", ds, tag, "x")[:-2]; os.makedirs(outdir, exist_ok=True)
    rows = []
    for f in files:
        img = tifffile.imread(f); gt = tifffile.imread(f.replace("_img.tif", "_masks.tif"))
        pred = model.eval(img, channel_axis=0 if img.ndim == 3 else None,
                          flow_threshold=0.4, cellprob_threshold=0.0)[0]
        tifffile.imwrite(os.path.join(outdir, os.path.basename(f).replace("_img", "_pred")), pred.astype(np.uint16))
        _, tp, fp, fn = metrics.average_precision([gt], [pred], threshold=THR)
        n_gt = len(np.unique(gt)) - 1
        rows += [row(ds, tag, os.path.basename(f)[:-8], t, tp[0, i], fp[0, i], fn[0, i], n_gt) for i, t in enumerate(THR)]
    write_rows(out("results", f"{ds}__{tag}.csv"), rows)
