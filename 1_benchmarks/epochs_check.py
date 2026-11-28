"""Epoch check for the cell benchmark: fine-tune Cellpose-SAM on cell_phase for N epochs (default 200) with the
same recipe as train_cpsam.py, under a separate model name (bench_cell_phase_eN), then evaluate on the held-out
test images exactly as eval_cpsam.py does. Writes results/cell_phase__finetuned_eN.csv and logs/train_cell_phase_eN.json
(below <output_root>/benchmarks/); does not touch the 400-epoch model or its results (Subheading 4.3).

Run in the cpsam env:  python epochs_check.py [n_epochs]
"""
import glob
import json
import os
import sys
import time

import numpy as np
import tifffile
from cellpose import io, metrics, models, train

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir
from common import OUT, data_dir, out, row, write_rows  # noqa: E402

n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
ds = "cell_phase"
data = data_dir(ds)
io.logger_setup()
imgs, labels, _, test_imgs, test_labels, _ = io.load_train_test_data(
    os.path.join(data, "train"), os.path.join(data, "test"),
    image_filter="_img", mask_filter="_masks", look_one_level_down=False)
model = models.CellposeModel(gpu=True)
(OUT / "models" / "models").mkdir(parents=True, exist_ok=True)  # train_seg saves to <save_path>/models/ but does not create it
t0 = time.time()
model_path, tr, te = train.train_seg(model.net, train_data=imgs, train_labels=labels, test_data=test_imgs,
                                     test_labels=test_labels, weight_decay=0.1, learning_rate=1e-5, n_epochs=n,
                                     model_name=f"bench_{ds}_e{n}", save_path=str(OUT / "models"))
json.dump({"model_path": str(model_path), "minutes": (time.time() - t0) / 60,
           "train_losses": [float(x) for x in tr], "test_losses": [float(x) for x in te]},
          open(out("logs", f"train_{ds}_e{n}.json"), "w"))

THR = np.round(np.arange(0.5, 0.91, 0.05), 2)
m = models.CellposeModel(gpu=True, pretrained_model=str(model_path))
rows = []
for f in sorted(glob.glob(os.path.join(data, "test", "*_img.tif"))):
    stem = os.path.basename(f)[:-8]
    gt = tifffile.imread(f.replace("_img.tif", "_masks.tif"))
    img = tifffile.imread(f)
    pred = m.eval(img, channel_axis=0 if img.ndim == 3 else None, flow_threshold=0.4, cellprob_threshold=0.0)[0]
    _, tp, fp, fn = metrics.average_precision([gt], [pred], threshold=THR)
    for k, t in enumerate(THR):
        rows.append(row(ds, f"finetuned_e{n}", stem, t, int(tp[0, k]), int(fp[0, k]), int(fn[0, k]), int(gt.max())))
write_rows(out("results", f"{ds}__finetuned_e{n}.csv"), rows)
print("DONE", model_path)
