"""Fine-tune Cellpose-SAM on one benchmark dataset (same hyper-parameters as the lab models).

Usage: train_cpsam.py <dataset> [n_epochs=400]   (chapter: cells 400 epochs, neurospheres 200)
-> <output_root>/benchmarks/models/models/bench_<dataset>
"""
import sys, os, json, time
from cellpose import io, models, train
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir
from common import OUT, data_dir, out

ds = sys.argv[1]                                   # e.g. cell_phase
n_epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 400
data = data_dir(ds)
io.logger_setup()
imgs, labels, _, test_imgs, test_labels, _ = io.load_train_test_data(
    os.path.join(data, "train"), os.path.join(data, "test"),
    image_filter="_img", mask_filter="_masks", look_one_level_down=False)
model = models.CellposeModel(gpu=True)
(OUT / "models" / "models").mkdir(parents=True, exist_ok=True)  # train_seg saves to <save_path>/models/ but does not create it
t0 = time.time()
model_path, train_losses, test_losses = train.train_seg(
    model.net, train_data=imgs, train_labels=labels,
    test_data=test_imgs, test_labels=test_labels,          # test loss is logged only; not used for model selection
    weight_decay=0.1, learning_rate=1e-5, n_epochs=n_epochs,
    model_name=f"bench_{ds}", save_path=str(OUT / "models"))
json.dump({"model_path": str(model_path), "minutes": (time.time() - t0) / 60,
           "train_losses": [float(x) for x in train_losses], "test_losses": [float(x) for x in test_losses]},
          open(out("logs", f"train_{ds}.json"), "w"))
print("DONE", model_path)
