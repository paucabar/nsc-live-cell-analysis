"""Final neurosphere model data (benchmark decided the upsampled scale): ALL annotations in train
= original sphere benchmark train + test (96 images, 2.48 um/px) + all 13 movie crops upsampled to 2.48 um/px.
The 'test' folder (3 held-out movie crops) only feeds the loss log, as in prepare_sphere_all.py.

Output: benchmarks/data/sphere_dens_all/{train,test}. Run after 05_prepare_density_data.py (any env).
"""
import glob
import os, sys
import shutil

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # 1_benchmarks (common)
from common import OUT as _OUT, data_dir

OUT = str(_OUT / "data" / "sphere_dens_all")
for split in ("train", "test"):
    os.makedirs(os.path.join(OUT, split), exist_ok=True)
srcs = (glob.glob(os.path.join(data_dir("sphere"), "*", "*.tif"))
        + glob.glob(os.path.join(data_dir("sphere_dens_up"), "*", "movie_*.tif")))
for f in srcs:
    shutil.copy2(f, os.path.join(OUT, "train"))
for f in glob.glob(os.path.join(data_dir("sphere_dens_up"), "test", "*.tif")):
    shutil.copy2(f, os.path.join(OUT, "test"))
print(len(glob.glob(os.path.join(OUT, "train", "*_img.tif"))), "train images,",
      len(glob.glob(os.path.join(OUT, "test", "*_img.tif"))), "loss-log images")
