"""Pretrained StarDist 2D_versatile_he (H&E histology, RGB input) on the phase-contrast sphere test set (CPU).

Reviewer-style check: is the H&E model a better pretrained baseline than 2D_versatile_fluo for
single-channel phase contrast? The grey image is copied into all three RGB channels; an inverted
variant (dark objects -> bright, as nuclei in fluorescence) is also run.
Outputs (<output_root>/benchmarks/): results/sphere__stardist_he_pretrained{,_inv}.csv, predictions/sphere/<tag>/.
"""
import os, glob, sys
import numpy as np, tifffile
from csbdeep.utils import normalize
from stardist.models import StarDist2D
from stardist.matching import matching
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir
from common import data_dir, out, row, stardist_pretrained, write_rows

dataset = "sphere"
model = stardist_pretrained("2D_versatile_he")

for tag, invert in [("stardist_he_pretrained", False), ("stardist_he_pretrained_inv", True)]:
    outdir = out("predictions", dataset, tag, "x")[:-2]; os.makedirs(outdir, exist_ok=True)
    rows = []
    for f in sorted(glob.glob(os.path.join(data_dir(dataset), "test", "*_img.tif"))):
        img = tifffile.imread(f).astype(np.float32)
        gt = tifffile.imread(f.replace("_img.tif", "_masks.tif"))
        if invert:
            img = img.max() - img
        rgb = np.repeat(normalize(img, 1, 99.8)[..., None], 3, axis=-1)
        pred, _ = model.predict_instances(rgb)
        tifffile.imwrite(os.path.join(outdir, os.path.basename(f).replace("_img", "_pred")), pred.astype(np.uint16))
        for t in np.round(np.arange(0.5, 0.91, 0.05), 2):
            m = matching(gt, pred, thresh=float(t))
            rows.append(row(dataset, tag, os.path.basename(f)[:-8], t, m.tp, m.fp, m.fn, m.n_true))
    print(tag, "predicted objects total:", sum(r["tp"] + r["fp"] for r in rows if r["iou"] == 0.5),
          "| GT:", sum(r["n_gt"] for r in rows if r["iou"] == 0.5),
          "| TP@0.5:", sum(r["tp"] for r in rows if r["iou"] == 0.5))
    write_rows(out("results", f"{dataset}__{tag}.csv"), rows)
