"""Summarise TrackMate merging runs on the density movies (objects >= 30 um, i.e. AREA >= 707 um^2, before linking).

Per movie and linking distance: continuity of >= 50 um spheres (fraction of spheres in 48-132 h with a link to
the next frame), median track span, merge events (a spot with >= 2 incoming links) and their plausibility by
area conservation (fused area / sum of parent areas in 0.7-1.2), and plausible fusions per 24 h window.

Run in the analysis env:  python -I tracking_summary.py   -> <output_root>/neurospheres/density/tracking/
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir
from common import OUT, tracking_dir

TR = str(tracking_dir())
RES = str(OUT / "tracking")
os.makedirs(RES, exist_ok=True)
DT = 3  # h per frame
rows, events = [], []
for e in sorted(glob.glob(os.path.join(TR, "*_edges.csv"))):
    key = os.path.basename(e).replace("_edges.csv", "")
    # <movie>_d<link> (merging distance = linking distance) or <movie>_d<link>_m<merge>
    movie, dist, mdist = re.match(r"(.+)_d(\d+)(?:_m(\d+))?$", key).groups()
    mdist = int(mdist or dist)
    E = pd.read_csv(e)
    S = pd.read_csv(e.replace("_edges", "_spots")).set_index("spot_id")
    S["diam"] = 2 * np.sqrt(S.area_um2 / np.pi)
    big = S[(S.diam >= 50) & S.frame.between(16, 44)]
    cont = big.index.isin(E.source_id).mean() if len(big) else np.nan
    spans = [np.ptp(S[S.track_id == t].frame.values) * DT for t in S[S.diam >= 50].track_id.dropna().unique()]
    indeg = E.groupby("target_id").size()
    for t in indeg[indeg > 1].index:
        parents = S.loc[E[E.target_id == t].source_id]
        r = S.loc[t, "area_um2"] / parents.area_um2.sum()
        events.append({"movie": movie, "max_dist": int(dist), "merge_dist": mdist, "time_h": int(S.loc[t, "frame"]) * DT,
                       "n_parents": len(parents), "child_diam": S.loc[t, "diam"],
                       "min_parent_diam": parents.diam.min(), "area_ratio": r,
                       "plausible": 0.7 <= r <= 1.2, "x_um": S.loc[t, "x_um"], "y_um": S.loc[t, "y_um"]})
    ev = pd.DataFrame([x for x in events if x["movie"] == movie and x["max_dist"] == int(dist)
                       and x["merge_dist"] == mdist])
    rows.append({"movie": movie, "max_dist": int(dist), "merge_dist": mdist, "continuity_ge50": round(cont, 2),
                 "median_span_h": float(np.median(spans)) if spans else np.nan,
                 "merges": len(ev), "plausible": int(ev.plausible.sum()) if len(ev) else 0})
summ = pd.DataFrame(rows)
ev = pd.DataFrame(events)
summ.to_csv(os.path.join(RES, "tracking_summary.csv"), index=False)
ev.to_csv(os.path.join(RES, "merge_events.csv"), index=False)
print(summ.to_string(index=False))
pl = ev[ev.plausible].assign(window=lambda d: (d.time_h // 24) * 24)
print("\nplausible fusions per 24 h window (start h):")
print(pl.pivot_table(index=["max_dist", "merge_dist", "movie"], columns="window", values="time_h", aggfunc="count",
                     fill_value=0).to_string())
