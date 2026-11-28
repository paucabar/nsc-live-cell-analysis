"""StarDist on the test images of one dataset (CPU): pretrained 2D_versatile_fluo or the fine-tuned model.

Usage: eval_stardist.py [stardist_pretrained|stardist_finetuned] [dataset=sphere]
"""
import os, glob
import numpy as np, tifffile
from csbdeep.utils import normalize
from stardist.models import StarDist2D
from stardist.matching import matching
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))  # python -I drops the script dir
from common import data_dir, out, row, stardist_basedir, stardist_pretrained, write_rows

tag = _s.argv[1] if len(_s.argv) > 1 else "stardist_pretrained"
dataset = _s.argv[2] if len(_s.argv) > 2 else "sphere"
if tag == "stardist_pretrained":
    model = stardist_pretrained("2D_versatile_fluo")
else:  # fine-tuned model, with its own optimised thresholds
    model = StarDist2D(None, name=f"bench_stardist_{dataset}", basedir=stardist_basedir(f"bench_stardist_{dataset}"))
outdir = out("predictions", dataset, tag, "x")[:-2]; os.makedirs(outdir, exist_ok=True)
rows = []
for f in sorted(glob.glob(os.path.join(data_dir(dataset), "test", "*_img.tif"))):
    img = tifffile.imread(f); gt = tifffile.imread(f.replace("_img.tif", "_masks.tif"))
    pred, _ = model.predict_instances(normalize(img, 1, 99.8))
    tifffile.imwrite(os.path.join(outdir, os.path.basename(f).replace("_img", "_pred")), pred.astype(np.uint16))
    for t in np.round(np.arange(0.5, 0.91, 0.05), 2):
        m = matching(gt, pred, thresh=float(t))
        rows.append(row(dataset, tag, os.path.basename(f)[:-8], t, m.tp, m.fp, m.fn, m.n_true))
write_rows(out("results", f"{dataset}__{tag}.csv"), rows)
