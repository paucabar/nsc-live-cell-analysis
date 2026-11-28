"""
Dataset A (20251124), phase only: an independent image-quality (focus) check on the 6-hourly subset
(0, 6, ..., 48 h; 972 images), cross-checking the CellProfiler focus flags used in step1.

Metric: variance of the Laplacian of the raw phase image (a standard sharpness measure; it drops
when an image is out of focus). Because cell density and morphology change over time, each image
is compared with all images of the same time point: robust z of log(variance of Laplacian)
(median / MAD). Images with robust z < -3.5 are flagged as out of focus.

Input: adherent/20251124/Raw/Phase (data record). Output: <output_root>/adherent/datasetA_focus_laplacian.csv

usage: python -I step0_focus_laplacian.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root (nslc)
from nslc.config import load_config

CFG = load_config()
OUT = CFG.output("adherent")
RAW = CFG.data / "adherent" / "20251124" / "Raw" / "Phase"
HOURS = range(0, 49, 6)  # 6-hourly subset
Z_MAX = 3.5


def main() -> None:
    rows = []
    # Incucyte names: VID<plate>_Phase_<well>_<field>_<DD>d<HH>h<MM>m.tif
    files = [p for p in sorted(RAW.glob("*_Phase_*_*_*.tif"))
             if p.stem.endswith("m") and p.stem[-3:-1] == "00"
             and int(p.stem[-9:-7]) * 24 + int(p.stem[-6:-4]) in HOURS]
    for p in files:
        _, _, well, fov, t = p.stem.split("_")
        img = tifffile.imread(p).astype(np.float32)
        rows.append({"well": well, "fov": int(fov), "time": t,
                     "time_h": int(t[0:2]) * 24 + int(t[3:5]),
                     "lap_var": float(ndi.laplace(img).var()), "img_sd": float(img.std())})
    d = pd.DataFrame(rows)
    d["log_lap"] = np.log(d.lap_var)
    g = d.groupby("time_h")["log_lap"]
    mad = g.transform(lambda s: np.median(np.abs(s - s.median())) * 1.4826)
    d["focus_z"] = (d.log_lap - g.transform("median")) / mad
    d["flag_focus"] = d.focus_z < -Z_MAX
    d.to_csv(OUT / "datasetA_focus_laplacian.csv", index=False)
    print(d.sort_values("focus_z").head(12).round(2).to_string())
    print("flagged:", int(d.flag_focus.sum()))


if __name__ == "__main__":
    main()
