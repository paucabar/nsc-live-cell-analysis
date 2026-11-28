"""Final neurosphere model data: ALL annotated images in train (benchmark recipe unchanged).
The 'test' folder only feeds the loss log during training (it is a subset of train), not evaluation."""
import os, glob, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir
from common import OUT, data_dir

B = str(OUT / "data")
for split in ("train", "test"):
    os.makedirs(os.path.join(B, "sphere_all", split), exist_ok=True)
for f in glob.glob(os.path.join(data_dir("sphere"), "*", "*.tif")):
    shutil.copy2(f, os.path.join(B, "sphere_all", "train"))
for f in glob.glob(os.path.join(data_dir("sphere"), "test", "*.tif")):
    shutil.copy2(f, os.path.join(B, "sphere_all", "test"))
print(len(glob.glob(os.path.join(B, "sphere_all", "train", "*_img.tif"))), "train images")
