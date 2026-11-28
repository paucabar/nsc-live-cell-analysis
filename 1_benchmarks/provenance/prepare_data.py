"""Build field-of-view-grouped train/test splits for the chapter's cell benchmark (cell_phase, cell_phase-nuc).

Original annotations are only read, never modified. Splits are by field of view
(FOV) so that near-identical frames of the same time-lapse never end up in both
train and test (the original Cellpose folders were split by frame).
"""
import glob, os, re, json, sys
import numpy as np, tifffile

# Provenance only: how the deposited dataset was built from the lab annotation folders, which are not
# deposited (the data record contains the result: benchmarks/<dataset>/{train,test}).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 1_benchmarks (common)
from common import OUT as _OUT

# usage: prepare_data.py <cell annotation folder (2-channel exports, *_data subfolders)> [<nucleus export folder>]
CELL_SRC = sys.argv[1]
NUC_SRC = sys.argv[2] if len(sys.argv) > 2 else None   # nucleus benchmark: not used in the chapter
OUT = str(_OUT / "data")

CELL_TEST_FOVS = {"Merged_E1_9", "Merged_E2_2", "Timelapse_C5_5"}
NUC_TEST_FOVS = {"Timelapse_C5_9", "Timelapse_C6_3", "Timelapse_C3_2", "Timelapse_C4_6", "Timelapse_C6_7"}  # v2: + 3 new FOVs (2026-11-08)
PHASE, NUC = 0, 1  # channel order in the 2-channel exports: [0: Phase, 1: NucLight Red]

fov = lambda name: re.sub(r"_frame\d+_img\.tif$", "", os.path.basename(name))

def write(dst, stem, img, mask):
    os.makedirs(dst, exist_ok=True)
    tifffile.imwrite(os.path.join(dst, stem + "_img.tif"), img)
    tifffile.imwrite(os.path.join(dst, stem + "_masks.tif"), mask.astype(np.uint16))

summary = {}
# --- whole-cell set (2-channel images, cell labels) -> phase-only and phase+nuc variants
imgs = sorted(glob.glob(os.path.join(CELL_SRC, "*_data", "*_img.tif")))
for f in imgs:
    img = tifffile.imread(f); mask = tifffile.imread(f.replace("_img.tif", "_mask.tif"))
    split = "test" if fov(f) in CELL_TEST_FOVS else "train"
    stem = os.path.basename(f)[:-8]
    write(os.path.join(OUT, "cell_phase", split), stem, img[PHASE], mask)
    write(os.path.join(OUT, "cell_phase-nuc", split), stem, img, mask)
    summary.setdefault(f"cell_{split}", []).append(stem)
# --- nucleus set (2-channel images, nucleus labels) -> red-only and phase+red variants
for f in (sorted(glob.glob(os.path.join(NUC_SRC, "images", "*_img.tif"))) if NUC_SRC else []):
    img = tifffile.imread(f)
    mask = tifffile.imread(os.path.join(NUC_SRC, "labels", os.path.basename(f).replace("_img.tif", "_mask.tif")))
    split = "test" if fov(f) in NUC_TEST_FOVS else "train"
    stem = os.path.basename(f)[:-8]
    write(os.path.join(OUT, "nuc_red", split), stem, img[NUC], mask)
    write(os.path.join(OUT, "nuc_phase-red", split), stem, img, mask)
    write(os.path.join(OUT, "nuc_phase", split), stem, img[PHASE], mask)  # label-free nuclei (labels drawn on red)
    summary.setdefault(f"nuc_{split}", []).append(stem)

ch_means = tifffile.imread(imgs[0]).reshape(2, -1).mean(1).round(1).tolist()
summary["channel_means_first_cell_image"] = ch_means
json.dump(summary, open(os.path.join(OUT, "splits.json"), "w"), indent=1)
print({k: len(v) if isinstance(v, list) else v for k, v in summary.items()})
