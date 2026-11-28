r"""Pixel-size demonstration (Fig. 2): the final neurosphere Cellpose-SAM model (bench_sphere_dens_all, trained at
2.48 um/px) applied to independent 4x control images at three effective pixel sizes.

Input (data record, read only): benchmarks/scale_demo/VID10264_Phase_<well>_1_02d12h00m_native_img.tif (4x, 1536 x 1152,
  2.82 um/px nominal; 60 h control wells B1-B4 of an independent experiment).
Scales: up2 (2x upsampled, ~1.41 um/px), native (~2.82 um/px), ds2 (2x downsampled, ~5.64 um/px).
Objects < 150 um^2 are discarded, as in the pipeline.
Output (<output_root>/benchmarks/scale_demo/): <stem>_<scale>_labels.tif (labels at the scale segmented) and
  scale_demo_summary.csv (objects, objects >= 50 um, median equivalent diameter per image and scale).

Run in the cpsam env:  python -I scale_demo.py [model_path]
"""
import csv
import glob
import os
import sys

import cv2
import numpy as np
import tifffile
from cellpose import models

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir
from common import DEPOSITED, OUT as _OUT, cpsam_model

SRC = str(DEPOSITED / "scale_demo")
OUT = str(_OUT / "scale_demo")
PX_NATIVE = 2.82
SCALES = {"up2": 2.0, "native": 1.0, "ds2": 0.5}
MIN_AREA_UM2 = 150

os.makedirs(OUT, exist_ok=True)
model = models.CellposeModel(gpu=True, pretrained_model=sys.argv[1] if len(sys.argv) > 1 else cpsam_model("bench_sphere_dens_all"))
rows = []
for f in sorted(glob.glob(os.path.join(SRC, "*_native_img.tif"))):
    stem = os.path.basename(f).replace("_native_img.tif", "")
    img = tifffile.imread(f)
    for name, s in SCALES.items():
        px = PX_NATIVE / s
        interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
        im = img if s == 1 else cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=interp)
        lab = model.eval(im, flow_threshold=0.4, cellprob_threshold=0.0)[0].astype(np.uint16)
        ids, areas = np.unique(lab[lab > 0], return_counts=True)
        a_um2 = areas * px * px
        small = ids[a_um2 < MIN_AREA_UM2]
        lab[np.isin(lab, small)] = 0
        a_um2 = a_um2[a_um2 >= MIN_AREA_UM2]
        d = 2 * np.sqrt(a_um2 / np.pi)
        tifffile.imwrite(os.path.join(OUT, f"{stem}_{name}_labels.tif"), lab, compression="zlib")
        rows.append({"image": stem, "scale": name, "pixel_um": round(px, 3), "objects": int(len(d)),
                     "objects_ge50um": int((d >= 50).sum()), "median_diam_um": round(float(np.median(d)), 1) if len(d) else ""})
        print(rows[-1], flush=True)
with open(os.path.join(OUT, "scale_demo_summary.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
