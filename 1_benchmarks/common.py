"""Paths and metric helpers shared by the benchmark scripts.

Data (annotated train/test sets) come from the data record (benchmarks/<dataset>/{train,test}); trained models
from <models_root>/benchmark/. Everything a script writes goes below <output_root>/benchmarks/ (data/, models/,
predictions/, results/, logs/). When a dataset or model has been (re)made by these scripts, the copy in
<output_root> is used instead of the deposited one, so each step can also be run on its own.

Per-image metric rows are written with the csv module (no pandas in the cpsam env).
"""
import csv
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root (nslc)
from nslc.config import load_config

CFG = load_config()
DEPOSITED = CFG.data / "benchmarks"
OUT = CFG.output("benchmarks")
DENSITY = CFG.data / "neurospheres" / "density"   # density movies and their annotation set


def data_dir(dataset: str) -> str:
    own = OUT / "data" / dataset
    return str(own if own.exists() else DEPOSITED / dataset)


def cpsam_model(name: str) -> str:
    """Fine-tuned Cellpose-SAM model file: trained here if available, else deposited."""
    own = OUT / "models" / "models" / name
    return str(own if own.exists() else CFG.models / "benchmark" / name)


def stardist_basedir(name: str) -> str:
    """Folder that contains the StarDist model folder <name>: trained here if available, else deposited."""
    own = OUT / "models"
    return str(own if (own / name).exists() else CFG.models / "benchmark")


def stardist_pretrained(name: str):
    """Pretrained StarDist model (2D_versatile_fluo or 2D_versatile_he).

    from_pretrained() downloads and extracts the model; on Windows it needs symbolic-link privileges, so on
    failure the extracted copy in ~/.keras/models/StarDist2D/<name>/<name>_extracted is loaded directly.
    """
    from stardist.models import StarDist2D
    try:
        return StarDist2D.from_pretrained(name)
    except Exception:
        return StarDist2D(None, name=f"{name}_extracted",
                          basedir=os.path.join(os.path.expanduser("~"), ".keras", "models", "StarDist2D", name))


def out(*parts: str) -> str:
    """Output path below <output_root>/benchmarks/ (parent folder created)."""
    p = OUT.joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return str(p)


FIELDS = ["dataset", "model", "image", "iou", "tp", "fp", "fn", "n_gt", "precision", "recall", "f1"]


def row(dataset, model, image, iou, tp, fp, fn, n_gt):
    tp, fp, fn = int(tp), int(fp), int(fn)
    return dict(dataset=dataset, model=model, image=image, iou=round(float(iou), 2), tp=tp, fp=fp, fn=fn,
                n_gt=int(n_gt), precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
                f1=2 * tp / max(2 * tp + fp + fn, 1))


def write_rows(path, rows):
    """Write one CSV per (dataset, model) run so partial results survive."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows(rows)
    f1 = [r["f1"] for r in rows]
    print(os.path.basename(path), "mean F1 over IoU 0.5-0.9:", round(statistics.mean(f1), 3) if f1 else None)
