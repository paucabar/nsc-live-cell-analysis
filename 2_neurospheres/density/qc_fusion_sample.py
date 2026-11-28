"""Visual QC of TrackMate merges on the density movies: random sample of plausible fusions + rejected merges.

For each sampled merge event (spot with >= 2 incoming links in <movie>_d<link>_edges.csv), shows the native phase
frame before the merge with the parent outlines and the frame of the merge with the fused (child) outline.
Outlines are the label-image contours (labels at 2.48 um/px, drawn on the 5.66 um/px movie).
Plausible = fused area / sum of parent areas in 0.7-1.2 (as in tracking_summary.py).

Run in the analysis env:  python -I qc_fusion_sample.py [link_dist=180] [n_plausible_per_movie=3] [n_rejected=4] [seed=1]
-> <output_root>/neurospheres/density/results/qc_fusions_d<link>.png
"""
import os
import sys

import numpy as np
import pandas as pd
import tifffile
from skimage.measure import find_contours
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir
from common import NAMES, OUT, labels_dir, stacks_dir, tracking_dir

RES = str(OUT / "results")
os.makedirs(RES, exist_ok=True)
LINK = int(sys.argv[1]) if len(sys.argv) > 1 else 180
N_PL = int(sys.argv[2]) if len(sys.argv) > 2 else 3
N_REJ = int(sys.argv[3]) if len(sys.argv) > 3 else 4
rng = np.random.default_rng(int(sys.argv[4]) if len(sys.argv) > 4 else 1)
PX_RAW, PX_LAB, DT = 5.659, 2.48, 3
MOVIES = NAMES
HALF_UM = 260  # crop half-width


def events(movie):
    pre = os.path.join(str(tracking_dir()), "%s_d%d" % (movie, LINK))
    S = pd.read_csv(pre + "_spots.csv").set_index("spot_id")
    E = pd.read_csv(pre + "_edges.csv")
    indeg = E.groupby("target_id").size()
    rows = []
    for t in indeg[indeg > 1].index:
        par = E[E.target_id == t].source_id.tolist()
        r = S.loc[t, "area_um2"] / S.loc[par, "area_um2"].sum()
        rows.append({"movie": movie, "child": t, "parents": par, "ratio": r, "plausible": 0.7 <= r <= 1.2})
    return S, pd.DataFrame(rows)


def outline(ax, lab, spot, x0, y0, color, lw=1.2):
    """Contour of the label under the spot centroid, in native-pixel crop coordinates."""
    f = int(spot.frame)
    yi, xi = int(round(spot.y_um / PX_LAB)), int(round(spot.x_um / PX_LAB))
    lid = lab[f, yi, xi]
    if lid == 0:   # centroid outside a non-convex object: fall back to a circle of equal area
        r = np.sqrt(spot.area_um2 / np.pi) / PX_RAW
        ax.add_patch(plt.Circle((spot.x_um / PX_RAW - x0, spot.y_um / PX_RAW - y0), r, fill=False, ec=color, lw=lw))
        return
    y_lo, x_lo = max(yi - 150, 0), max(xi - 150, 0)
    sub = lab[f, y_lo:yi + 150, x_lo:xi + 150] == lid
    for c in find_contours(sub.astype(float), 0.5):
        ax.plot((c[:, 1] + x_lo) * PX_LAB / PX_RAW - x0, (c[:, 0] + y_lo) * PX_LAB / PX_RAW - y0, color=color, lw=lw)


picked = []
cache = {}
for m in MOVIES:
    S, ev = events(m)
    cache[m] = S
    pl = ev[ev.plausible]
    picked += [r for _, r in pl.sample(min(N_PL, len(pl)), random_state=rng.integers(1e9)).iterrows()]
rej = pd.concat([events(m)[1] for m in MOVIES])
rej = rej[~rej.plausible]
picked += [r for _, r in rej.sample(min(N_REJ, len(rej)), random_state=rng.integers(1e9)).iterrows()]

cols = 4  # 2 events per row, 2 panels each
nrow = int(np.ceil(len(picked) / 2))
fig, axes = plt.subplots(nrow, cols, figsize=(cols * 2.3, nrow * 2.5))
axes = np.atleast_2d(axes)
for ax in axes.ravel():
    ax.axis("off")
movies_px, labels = {}, {}
for k, ev in enumerate(picked):
    m = ev.movie
    if m not in movies_px:
        movies_px[m] = tifffile.imread(os.path.join(str(stacks_dir()), m + ".tif"))
        labels[m] = tifffile.imread(os.path.join(str(labels_dir()), m + "_labels.tif")).squeeze()
    mov, lab, S = movies_px[m], labels[m], cache[m]
    lo, hi = np.percentile(mov, [0.2, 99.8])
    child = S.loc[ev.child]
    par = S.loc[ev.parents]
    cx, cy = child.x_um / PX_RAW, child.y_um / PX_RAW
    h = HALF_UM / PX_RAW
    x0, y0 = int(max(cx - h, 0)), int(max(cy - h, 0))
    x1, y1 = int(min(cx + h, mov.shape[2])), int(min(cy + h, mov.shape[1]))
    r, c = divmod(k, 2)
    for j, (frame, spots, cols_) in enumerate([(int(par.frame.min()), par, ["tab:blue", "tab:orange", "tab:green"]),
                                               (int(child.frame), [child], ["white"])]):
        ax = axes[r, 2 * c + j]
        ax.imshow(mov[frame, y0:y1, x0:x1], cmap="gray", vmin=lo, vmax=hi)
        for i, sp in enumerate(spots.itertuples() if isinstance(spots, pd.DataFrame) else spots):
            outline(ax, lab, sp, x0, y0, cols_[i % len(cols_)])
        tag = "plausible" if ev.plausible else "REJECTED"
        ax.set_title("%s %d h%s" % (m.split("_")[0] + " c/uL", frame * DT,
                                    "" if j == 0 else "\n%s, ratio %.2f" % (tag, ev.ratio)), fontsize=7)
plt.tight_layout()
out = os.path.join(RES, "qc_fusions_d%d.png" % LINK)
plt.savefig(out, dpi=130)
print(out, len(picked), "events")
