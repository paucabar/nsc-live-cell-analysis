"""Readouts over time for the seeding-density movies (one well per density, no statistics; Subheading 2.4, Fig. 3).

Per movie and frame, from the label images (segment_movies.py; 2.48 um/px, border objects removed), keeping
objects >= 150 um^2 (as in the chapter's other neurosphere analyses):
  n_all            all objects
  n_ge30           objects with equivalent diameter >= 30 um (= the objects that are tracked)
  n_ge50           objects >= 50 um
  area_mm2         total object area
  pct_lt50 / pct_50_100 / pct_gt100   size classes (% of objects)
Fusions from TrackMate (tracking/<movie>_d<link>_*, link = merge distance), per frame of the fused spot:
  merges           all merge events (spot with >= 2 incoming links)
  fus_plausible    area-conserving merges (fused area / sum of parent areas 0.7-1.2)
  fus_close        plausible AND parents' edges <= CLOSE_UM apart in the frame before (circle approximation)

Also (as plotted in Fig. 3): size classes of objects >= 30 um at 48, 96 and 138 h, and plausible/close fusions
per 24-h window.

Run in the analysis env:  python -I readouts.py [link=180]
-> <output_root>/neurospheres/density/results/: density_readouts.csv (per frame), density_size_classes.csv,
   density_fusions_by_window.csv, and a summary printed at selected times.
"""
import os
import sys

import numpy as np
import pandas as pd
import tifffile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir
from common import MOVIES, OUT, labels_dir, tracking_dir

RES = str(OUT / "results")
os.makedirs(RES, exist_ok=True)
LINK = int(sys.argv[1]) if len(sys.argv) > 1 else 180
PX, DT, MIN_AREA, CLOSE_UM = 2.48, 3, 150.0, 30.0


def fusions(movie):
    pre = os.path.join(str(tracking_dir()), "%s_d%d" % (movie, LINK))
    S = pd.read_csv(pre + "_spots.csv").set_index("spot_id")
    E = pd.read_csv(pre + "_edges.csv")
    S["r"] = np.sqrt(S.area_um2 / np.pi)
    indeg = E.groupby("target_id").size()
    rows = []
    for t in indeg[indeg > 1].index:
        p = S.loc[E[E.target_id == t].source_id]
        plaus = 0.7 <= S.loc[t, "area_um2"] / p.area_um2.sum() <= 1.2
        close = False
        if plaus and p.frame.nunique() == 1:   # both parents in the same frame (no gap-closed parent)
            a, b = p.iloc[0], p.iloc[1]
            close = np.hypot(a.x_um - b.x_um, a.y_um - b.y_um) - a.r - b.r <= CLOSE_UM
        rows.append({"frame": int(S.loc[t, "frame"]), "plausible": plaus, "close": close})
    ev = pd.DataFrame(rows)
    return ev.groupby("frame").agg(merges=("plausible", "size"), fus_plausible=("plausible", "sum"),
                                   fus_close=("close", "sum"))


rows = []
for movie, dens in MOVIES:
    lab = tifffile.imread(os.path.join(str(labels_dir()), movie + "_labels.tif")).squeeze()
    fov_mm2 = lab.shape[1] * lab.shape[2] * PX ** 2 / 1e6
    fus = fusions(movie)
    for f in range(lab.shape[0]):
        a = np.bincount(lab[f].ravel())[1:] * PX ** 2
        a = a[a >= MIN_AREA]
        d = 2 * np.sqrt(a / np.pi)
        n = len(a)
        rows.append({"movie": movie, "cells_per_uL": dens, "frame": f, "time_h": f * DT, "n_all": n,
                     "n_ge30": int((d >= 30).sum()), "n_ge50": int((d >= 50).sum()), "area_mm2": a.sum() / 1e6,
                     "pct_lt50": 100 * (d < 50).mean() if n else np.nan,
                     "pct_50_100": 100 * ((d >= 50) & (d <= 100)).mean() if n else np.nan,
                     "pct_gt100": 100 * (d > 100).mean() if n else np.nan,
                     "fov_mm2": fov_mm2,
                     **{k: int(fus[k].get(f, 0)) for k in ("merges", "fus_plausible", "fus_close")}})
R = pd.DataFrame(rows)
R.to_csv(os.path.join(RES, "density_readouts.csv"), index=False)

# Size classes among objects >= 30 um at selected times (Fig. 3), from the label images
SIZE_TIMES_H = [48, 96, 138]
rows = []
for movie, dens in MOVIES:
    lab = tifffile.imread(os.path.join(str(labels_dir()), movie + "_labels.tif"), key=None).squeeze()
    for h in SIZE_TIMES_H:
        a = np.bincount(lab[h // DT].ravel())[1:] * PX ** 2
        d = 2 * np.sqrt(a[a >= MIN_AREA] / np.pi)
        d = d[d >= 30]
        rows.append({"dens": dens, "time_h": h, "n": len(d), "lt50": 100 * (d < 50).mean(),
                     "50_100": 100 * ((d >= 50) & (d <= 100)).mean(), "gt100": 100 * (d > 100).mean()})
pd.DataFrame(rows).round(2).to_csv(os.path.join(RES, "density_size_classes.csv"), index=False)

# Plausible and close fusions per 24-h window (Fig. 3)
F = R.assign(win=(R.time_h // 24) * 24).groupby(["cells_per_uL", "win"])[["fus_plausible", "fus_close"]].sum().reset_index()
F.to_csv(os.path.join(RES, "density_fusions_by_window.csv"), index=False)

pd.set_option("display.width", 200)
times = [0, 12, 24, 48, 72, 96, 120, 138]
for col in ["n_all", "n_ge30", "n_ge50", "area_mm2", "pct_gt100"]:
    print("\n" + col)
    print(R[R.time_h.isin(times)].pivot(index="cells_per_uL", columns="time_h", values=col).round(3).to_string())
print("\nfusions per 24 h window (plausible / close), link = merge = %d um" % LINK)
R["win"] = (R.time_h // 24) * 24
print(R.groupby(["cells_per_uL", "win"])[["fus_plausible", "fus_close"]].sum().unstack("win").to_string())
print("\nobjects lost vs fusions (from the all-object peak to the end)")
for (movie, dens), g in R.groupby(["movie", "cells_per_uL"]):
    pk = g.n_all.idxmax()
    after = g.loc[pk:]
    print("%5.1f c/uL: peak %d at %d h -> %d at 138 h (lost %d; <30 um %+d, >=30 um %+d); fusions after peak: "
          "plausible %d, close %d" % (dens, g.n_all[pk], g.time_h[pk], g.n_all.iloc[-1], g.n_all[pk] - g.n_all.iloc[-1],
                                      (g.n_all - g.n_ge30).iloc[-1] - (g.n_all - g.n_ge30)[pk],
                                      g.n_ge30.iloc[-1] - g.n_ge30[pk], after.fus_plausible.iloc[1:].sum(),
                                      after.fus_close.iloc[1:].sum()))
