"""Fine-tune pretrained StarDist 2D_versatile_fluo on the training images of one dataset (CPU).

Validation = a subset of the TRAINING split (default FOV Timelapse_C6_4) so held-out test data stay untouched;
it is also used by StarDist to optimise the probability/NMS thresholds.
Usage: train_stardist.py <epochs> <steps_per_epoch> [dataset=sphere] [val_substring=_B3_]
(chapter: train_stardist.py 100 100 sphere _B3_)  -> <output_root>/benchmarks/models/bench_stardist_<dataset>/
"""
import os, sys, glob, shutil, json, time
import numpy as np, tifffile
from csbdeep.utils import normalize
from stardist import fill_label_holes
from stardist.models import StarDist2D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir
from common import OUT, data_dir, out, stardist_pretrained

epochs, steps = int(sys.argv[1]), int(sys.argv[2])
dataset = sys.argv[3] if len(sys.argv) > 3 else "sphere"
val_key = sys.argv[4] if len(sys.argv) > 4 else "_B3_"
src = str(stardist_pretrained("2D_versatile_fluo").logdir)   # pretrained weights to start from
basedir, name = str(OUT / "models"), f"bench_stardist_{dataset}"
dst = os.path.join(basedir, name)
os.makedirs(basedir, exist_ok=True)
if os.path.exists(dst): shutil.rmtree(dst)
shutil.copytree(src, dst)                                   # start from pretrained weights

files = sorted(glob.glob(os.path.join(data_dir(dataset), "train", "*_img.tif")))
X = [normalize(tifffile.imread(f), 1, 99.8) for f in files]
Y = [fill_label_holes(tifffile.imread(f.replace("_img.tif", "_masks.tif"))) for f in files]
is_val = [val_key in os.path.basename(f) for f in files]
Xt = [x for x, v in zip(X, is_val) if not v]; Yt = [y for y, v in zip(Y, is_val) if not v]
Xv = [x for x, v in zip(X, is_val) if v];     Yv = [y for y, v in zip(Y, is_val) if v]
print(f"train {len(Xt)} / val {len(Xv)} images")

def augment(x, y):
    k = np.random.randint(4); x, y = np.rot90(x, k), np.rot90(y, k)
    if np.random.rand() > 0.5: x, y = np.fliplr(x), np.fliplr(y)
    x = x * np.random.uniform(0.7, 1.3) + np.random.uniform(-0.1, 0.1)
    return x, y

model = StarDist2D(None, name=name, basedir=basedir)        # loads weights_best.h5 from the copied folder
model.config.train_epochs = epochs
model.config.train_steps_per_epoch = steps
model.config.train_learning_rate = 1e-4                    # lower than default 3e-4 for fine-tuning
model.config.train_patch_size = (256, 256)
model.config.train_batch_size = 4
model.config.train_tensorboard = False                    # TensorBoard not installed in the env
model.prepare_for_training()
t0 = time.time()
hist = model.train(Xt, Yt, validation_data=(Xv, Yv), augmenter=augment, epochs=epochs, steps_per_epoch=steps)
model.optimize_thresholds(Xv, Yv)
json.dump({"minutes": (time.time() - t0) / 60, "loss": [float(v) for v in hist.history["loss"]],
           "val_loss": [float(v) for v in hist.history["val_loss"]], "thresholds": model.thresholds._asdict()},
          open(out("logs", f"train_stardist_{dataset}.json"), "w"))
print("DONE", time.time() - t0)
