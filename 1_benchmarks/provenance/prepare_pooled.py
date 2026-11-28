"""Pooled phase-only cell dataset that mirrors the training data of the adherent analysis model
(cpsam_nsc-bend_incucyte_phase_20x_v0_1); the model trained on it (bench_cell_pooled) is the held-out evaluation
model of Subheading 3.2.

train = cell-benchmark training FOVs (from cell_phase/train) + the coculture annotations of experiment 20260507
test  = cell-benchmark held-out FOVs (cell_phase/test) + the Control/BMP4 monoculture annotations of 20260507
Coculture images are only used for training: they add diversity but are out of scope for evaluation.
"""
import glob, os, shutil, sys
import numpy as np, tifffile

# Provenance only: how the deposited dataset was built from the lab annotation folders, which are not
# deposited (the data record contains the result: benchmarks/<dataset>/{train,test}).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 1_benchmarks (common)
from common import OUT as _OUT, data_dir

SRC = sys.argv[1]   # usage: prepare_pooled.py <20260507 annotation folder (VID*_img.tif / _mask.tif)>
OUT = str(_OUT / "data" / "cell_pooled")
# Monoculture wells (plate maps: 20260507 Metadata\plate_map.csv); everything else from VID10260/VID10263 is coculture
MONO = {"VID10263_Phase_B1": "Control", "VID10263_Phase_F1": "BMP4", "VID10263_Phase_G3": "BMP4",
        "VID10263_Phase_G4": "BMP4", "VID10263_Phase_H2": "BMP4", "VID10263_Phase_H4": "BMP4"}

for split in ("train", "test"):
    os.makedirs(os.path.join(OUT, split), exist_ok=True)
    for f in glob.glob(os.path.join(data_dir("cell_phase"), split, "*")):
        shutil.copy2(f, os.path.join(OUT, split))
n = {"train": 0, "test": 0}
for f in sorted(glob.glob(os.path.join(SRC, "VID*_img.tif"))):
    stem = os.path.basename(f)[:-8]
    well = "_".join(stem.split("_")[:3])
    split = "test" if well in MONO else "train"
    img = tifffile.imread(f)
    img = img if img.ndim == 2 else img[0]
    mask = tifffile.imread(f.replace("_img.tif", "_mask.tif"))
    tifffile.imwrite(os.path.join(OUT, split, stem + "_img.tif"), img)
    tifffile.imwrite(os.path.join(OUT, split, stem + "_masks.tif"), mask.astype(np.uint16))
    n[split] += 1
print("added from 20260507:", n, "| totals:",
      {s: len(glob.glob(os.path.join(OUT, s, "*_img.tif"))) for s in ("train", "test")})
