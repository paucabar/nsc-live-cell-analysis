"""Crops of the density movies for annotation (fine-tuning the neurosphere model on these movies).

Crops are cut at the movie pixel size (5.66 um/px, no resampling), a quarter of the frame each (417 x 315 px;
about twice the area of the existing training images). Masks can later be exported from the QuPath
annotations at either pixel size, so the training/inference scale is decided by the benchmark. Chosen to cover
small spheres and early aggregation (10 and 20 cells/uL, 36-72 h), the centre of the field where the model missed
small spheres, large late spheres, and empty background where the model made ring-shaped false detections
(2.5 cells/uL). Annotation rule: every compact, smooth-outlined sphere, including small ones (< 50 um).

Output: neurospheres_density/annotation/images/<density>_<well>_<time>h_y<y>x<x>.tif (uint8, 5.66 um/px in the
ImageJ metadata) and crops.csv.

Run in the cpsam env:  python -I 04_make_annotation_set.py
"""
import csv
import os
import sys

import tifffile

# Provenance: how the annotation crops (data record: neurospheres/density/annotation/) were cut from the movies.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 1_benchmarks (common)
from common import DENSITY, OUT as _OUT

DATA = str(DENSITY / "stacks")
OUT = str(_OUT / "density_annotation" / "images")
PX = 4720 / 834
PX_TRAIN = 2.48
S = PX / PX_TRAIN
CW, CH = 417, 315  # a quarter of the 834 x 630 px movie frame (2.36 x 1.78 mm)

# (movie, time_h, crop origin y, x in the 834 x 630 px movie frame); (157, 208) = centre of the field
CROPS = [
    ("20_F11", 36, 157, 208),   # centre, small spheres, aggregation starts
    ("20_F11", 48, 0, 0),       # held out (benchmark)
    ("20_F11", 60, 315, 417),
    ("20_F11", 72, 157, 208),
    ("20_F11", 138, 0, 417),    # large late spheres
    ("10_F10", 48, 315, 0),
    ("10_F10", 60, 157, 208),   # centre, small spheres; held out (benchmark)
    ("10_F10", 72, 0, 208),
    ("10_F10", 96, 315, 417),
    ("5_F9", 72, 157, 0),
    ("5_F9", 96, 0, 417),
    ("2.5_G8", 0, 315, 0),      # empty background, ring-shaped false detections
    ("2.5_G8", 138, 157, 208),  # sparse spheres + false detections in the centre; held out (benchmark)
]

HELD_OUT = {"20_F11_048h_y0x0", "10_F10_060h_y157x208", "2.5_G8_138h_y157x208"}
os.makedirs(OUT, exist_ok=True)
stacks = {}
rows = []
for name, t, y, x in CROPS:
    if name not in stacks:
        stacks[name] = tifffile.imread(os.path.join(DATA, f"{name}.tif"))
    img = stacks[name][t // 3]
    crop = img[y:y + CH, x:x + CW]
    assert crop.shape == (CH, CW), (name, t, crop.shape, img.shape)
    stem = f"{name}_{t:03d}h_y{y}x{x}"
    tifffile.imwrite(os.path.join(OUT, f"{stem}.tif"), crop, imagej=True,
                     resolution=(1 / PX, 1 / PX), metadata={"unit": "um"})
    rows.append({"image": stem, "movie": name, "time_h": t, "y": y, "x": x, "pixel_um": round(PX, 3),
                 "held_out": stem in HELD_OUT})
    print(stem, crop.shape, flush=True)
with open(str(_OUT / "density_annotation" / "crops.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
