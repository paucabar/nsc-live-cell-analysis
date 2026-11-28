r"""Neurosphere benchmark data: the annotations behind cpsam_neurosphere_4x_v0_0 (actually 10x, 1.24 um/px,
exported at downsample 2 -> 2.48 um/px), re-split by WELL instead of by field.

Source (read-only; not deposited): the Training folder of experiment 20260121, with {train,test}_data subfolders.
Plate 1 = VID10189; B1-B4 Control, B5-B6 CTSD 1:200 (plate_map.csv). Test wells: B4 (Control) + B6 (CTSD).
"""
import glob, os, re, shutil, json, sys
import numpy as np, tifffile

# Provenance only: how the deposited dataset was built from the lab annotation folders, which are not
# deposited (the data record contains the result: benchmarks/<dataset>/{train,test}).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 1_benchmarks (common)
from common import OUT as _OUT

SRC = sys.argv[1]   # usage: prepare_spheres.py <Training folder>
OUT = str(_OUT / "data" / "sphere")
TEST_WELLS = {"B4", "B6"}
summary = {}
for f in sorted(glob.glob(os.path.join(SRC, "*_data", "*_img.tif"))):
    stem = os.path.basename(f)[:-8]
    well = re.search(r"_Phase_([A-H]\d+)_", stem).group(1)
    split = "test" if well in TEST_WELLS else "train"
    os.makedirs(os.path.join(OUT, split), exist_ok=True)
    tifffile.imwrite(os.path.join(OUT, split, stem + "_img.tif"), tifffile.imread(f))
    tifffile.imwrite(os.path.join(OUT, split, stem + "_masks.tif"),
                     tifffile.imread(f.replace("_img.tif", "_mask.tif")).astype(np.uint16))
    summary.setdefault(split, []).append(stem)
json.dump(summary, open(os.path.join(OUT, "split.json"), "w"), indent=1)
print({k: len(v) for k, v in summary.items()})
