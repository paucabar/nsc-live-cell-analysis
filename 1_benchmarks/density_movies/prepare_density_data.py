"""Benchmark datasets for fine-tuning the neurosphere model on the density movies.

Masks are rasterised from the QuPath annotations (GeoJSON, pixel coordinates of the 5.66 um/px crops) at two
pixel sizes:
  native : crops as annotated (5.66 um/px)
  up     : crops upsampled to the training pixel size of the neurosphere model (2.48 um/px; bilinear, as in
           02_test_model.py), polygons scaled by the same factor
Each dataset (benchmarks/data/sphere_dens_<scale>/) = original sphere benchmark train split (2.48 um/px,
unchanged) + the 10 non-held-out movie crops in train; the 3 held-out crops in test (test loss log only).
The held-out crops at both scales also go to neurospheres_density/annotation/holdout_<scale>/ for evaluation.

Run in the cpsam env:  python -I 05_prepare_density_data.py
"""
import csv
import glob
import json
import os
import sys
import shutil

import cv2
import numpy as np
import tifffile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 1_benchmarks (common)
from common import DENSITY, OUT, data_dir

ANN = str(DENSITY / "annotation")          # deposited: images/, geojson/, crops.csv
BENCH = str(OUT / "data")                  # sphere_dens_{up,native} are written here
HOLD = str(OUT / "density_annotation")     # holdout_{up,native} are written here
PX = 4720 / 834
S = PX / 2.48
SCALES = {"native": 1.0, "up": S}

held = {r["image"]: r["held_out"] == "True" for r in csv.DictReader(open(os.path.join(ANN, "crops.csv")))}


def rasterise(geojson, shape, s):
    fc = json.load(open(geojson))
    feats = fc["features"] if isinstance(fc, dict) else fc
    lab = np.zeros(shape, np.uint16)
    overlap = 0
    for k, ft in enumerate(feats, start=1):
        g = ft["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        m = np.zeros(shape, np.uint8)
        for p in polys:
            ring = (np.array(p[0], float) * s - 0.5) * 16  # pixel centres at integer coords; 4-bit sub-pixel shift
            cv2.fillPoly(m, [np.round(ring).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
        overlap += int(((m > 0) & (lab > 0)).sum())
        lab[m > 0] = k
    return lab, overlap


for sc, s in SCALES.items():
    ds = os.path.join(BENCH, f"sphere_dens_{sc}")
    hold = os.path.join(HOLD, f"holdout_{sc}")
    for d in (os.path.join(ds, "train"), os.path.join(ds, "test"), hold):
        os.makedirs(d, exist_ok=True)
    for f in glob.glob(os.path.join(data_dir("sphere"), "train", "*.tif")):
        shutil.copy2(f, os.path.join(ds, "train"))
    for stem, is_held in held.items():
        img = tifffile.imread(os.path.join(ANN, "images", f"{stem}.tif"))
        if s != 1:
            img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_LINEAR)
        lab, ov = rasterise(os.path.join(ANN, "geojson", f"{stem}.geojson"), img.shape, s)
        dests = [os.path.join(ds, "test"), hold] if is_held else [os.path.join(ds, "train")]
        for d in dests:
            tifffile.imwrite(os.path.join(d, f"movie_{stem}_img.tif"), img)
            tifffile.imwrite(os.path.join(d, f"movie_{stem}_masks.tif"), lab)
        print(sc, stem, img.shape, "objects", int(lab.max()), "kept", len(np.unique(lab)) - 1,
              "overlap px", ov, "HELD OUT" if is_held else "", flush=True)
    print(sc, "train images:", len(glob.glob(os.path.join(ds, "train", "*_img.tif"))))
