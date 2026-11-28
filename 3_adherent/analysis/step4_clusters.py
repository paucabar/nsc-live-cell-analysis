"""
Dataset A (20251124): unsupervised morphological classes (Box 5 example).

Cells (after image QC and the dead-cell rule) are described by the 17 named size, shape and skeleton
features (log-transformed when strictly positive and right-skewed), standardised, reduced to 5 principal
components and clustered with k-means (k = 3; k = 4 reported for comparison). Clusters are named from their
median features. Fractions of cells per class are computed per animal and condition at each time point;
branched-class fractions are compared at 48 h with a paired t-test across animals.

Outputs (<output_root>/adherent/): datasetA_clusters_cells.pkl, datasetA_clusters_summary.csv,
datasetA_clusters_fractions.csv, datasetA_clusters.json

usage: python -I step4_clusters.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script dir
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root (nslc)
from nslc.config import load_config
from common import NAMED_FEATURES, PIXEL_UM, SKEL

CFG = load_config()
OUT = CFG.output("adherent")
K = 3


def main() -> None:
    per = pd.read_csv(OUT / "datasetA_images.csv")
    bad = set(per.loc[per.flag_outlier, "ImageNumber"])
    c = pd.read_pickle(OUT / "datasetA_cells.pkl")
    c = c[~c.ImageNumber.isin(bad) & ~c.dead_rule].copy()
    X = c[list(NAMED_FEATURES)].astype(float).copy()
    for k in X.columns:
        if (X[k] > 0).all() and X[k].skew() > 1:
            X[k] = np.log1p(X[k])
    Z = StandardScaler().fit_transform(X.fillna(X.median()))
    P = PCA(n_components=5, random_state=0).fit_transform(Z)
    log = {}
    for k in (K, 4):
        lab = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(P)
        c[f"cl{k}"] = lab
        s = c.groupby(f"cl{k}").agg(n=(f"cl{k}", "size"),
                                    area_um2=("AreaShape_Area", lambda v: np.median(v) * PIXEL_UM ** 2),
                                    form_factor=("AreaShape_FormFactor", "median"),
                                    eccentricity=("AreaShape_Eccentricity", "median"),
                                    branch_ends=(SKEL["ends"], "median"),
                                    skeleton_um=(SKEL["length"], lambda v: np.median(v) * PIXEL_UM))
        log[f"k{k}"] = s.round(3).reset_index().to_dict("records")
    # name the k = 3 classes from their medians: most branch ends = branched; highest form factor = round
    s = c.groupby("cl3").agg(ends=(SKEL["ends"], "median"), ff=("AreaShape_FormFactor", "median"),
                             skel=(SKEL["length"], "median"))
    branched = s.skel.idxmax(); rnd = s.ff.idxmax()
    names = {cl: ("branched" if cl == branched else "round" if cl == rnd else "bipolar") for cl in s.index}
    c["cls"] = c.cl3.map(names)
    summ = c.groupby("cls").agg(n=("cls", "size"),
                                area_um2=("AreaShape_Area", lambda v: np.median(v) * PIXEL_UM ** 2),
                                form_factor=("AreaShape_FormFactor", "median"),
                                eccentricity=("AreaShape_Eccentricity", "median"),
                                branch_ends=(SKEL["ends"], "median"),
                                skeleton_um=(SKEL["length"], lambda v: np.median(v) * PIXEL_UM)).round(3)
    summ.to_csv(OUT / "datasetA_clusters_summary.csv")
    f = (c.groupby(["animal", "condition", "time_h"])["cls"].value_counts(normalize=True)
         .rename("fraction").reset_index())
    f.to_csv(OUT / "datasetA_clusters_fractions.csv", index=False)
    m = f.groupby(["condition", "time_h", "cls"])["fraction"].mean().unstack()
    log["mean_fractions"] = {f"{cnd} {t:g} h": m.loc[(cnd, t)].round(3).to_dict()
                             for cnd in ("Control", "BMP4") for t in (0, 12, 24, 48) if (cnd, t) in m.index}
    for t in (12, 24, 48):
        b = f[(f.time_h == t) & (f.cls == "branched")].pivot(index="animal", columns="condition", values="fraction")
        log[f"branched_{t:g}h"] = {"control": b.Control.round(3).tolist(), "bmp4": b.BMP4.round(3).tolist(),
                                   "p_paired_t": round(float(stats.ttest_rel(b.BMP4, b.Control).pvalue), 4)}
    c[["ImageNumber", "ObjectNumber", "cl3", "cl4", "cls"]].to_pickle(OUT / "datasetA_clusters_cells.pkl")
    (OUT / "datasetA_clusters.json").write_text(json.dumps(log, indent=1, default=str), encoding="utf-8")
    print(summ.to_string()); print(json.dumps({k: v for k, v in log.items() if not k.startswith("k")}, indent=1))


if __name__ == "__main__":
    main()
