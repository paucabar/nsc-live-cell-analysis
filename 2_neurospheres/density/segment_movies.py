"""Segment the four density movies with the final neurosphere model (bench_sphere_dens_all).

Each frame is upsampled to the training pixel size (5.66 -> 2.48 um/px, bilinear, as in the benchmark) and
segmented with Cellpose-SAM defaults. Objects touching the image border are removed (as for Fig. 3 v6).
Output (<output_root>/neurospheres/density/labels/): <name>_labels.tif (uint16 TZCYX ImageJ stack, 2.48 um/px, 180 min
frame interval) for TrackMate, and <name>_phase_up.tif (the upsampled phase frames, for figures).

Run in the cpsam env:  python -I segment_movies.py [model_path]   (default: models/benchmark/bench_sphere_dens_all)
"""
import os
import sys

import cv2
import numpy as np
import tifffile
from cellpose import models

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir
from common import MODEL, NAMES, OUT as _OUT, stacks_dir

DATA = str(stacks_dir())
OUT = str(_OUT / "labels")
PX = 4720 / 834
PX_UP = 2.48
S = PX / PX_UP
META = {"axes": "TZCYX", "unit": "micron", "finterval": 180, "tunit": "min"}



def clear_border(lab):
    """Remove labels touching the image border (skimage is not installed in the cpsam env)."""
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    out = lab.copy()
    out[np.isin(out, edge[edge > 0])] = 0
    return out


os.makedirs(OUT, exist_ok=True)
model = models.CellposeModel(gpu=True, pretrained_model=sys.argv[1] if len(sys.argv) > 1 else str(MODEL))
for name in NAMES:
    out = os.path.join(OUT, f"{name}_labels.tif")
    if os.path.exists(out):
        continue
    stack = tifffile.imread(os.path.join(DATA, f"{name}.tif"))
    ups, labs = [], []
    for fr in stack:
        up = cv2.resize(fr, (round(fr.shape[1] * S), round(fr.shape[0] * S)), interpolation=cv2.INTER_LINEAR)
        lab = model.eval(up, flow_threshold=0.4, cellprob_threshold=0.0)[0].astype(np.uint16)
        ups.append(up)
        labs.append(clear_border(lab).astype(np.uint16))
    tifffile.imwrite(out, np.stack(labs)[:, None, None], imagej=True, resolution=(1 / PX_UP, 1 / PX_UP), metadata=META)
    tifffile.imwrite(out.replace("_labels.tif", "_phase_up.tif"), np.stack(ups)[:, None, None], imagej=True,
                     resolution=(1 / PX_UP, 1 / PX_UP), metadata=META)
    print(name, "frames", len(labs), "objects/frame (last)", len(np.unique(labs[-1])) - 1, flush=True)
