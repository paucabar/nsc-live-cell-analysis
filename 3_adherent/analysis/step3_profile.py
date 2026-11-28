"""
Dataset A (20251124): well-level morphological profiling, Control vs BMP4, following the original
lab profiling approach (dead-cell filter -> per-well mean/median/SD -> wells with < 10 cells removed
-> Z-score to Control -> NaN/variance, reproducibility and |r| > 0.9 filters -> PCA, MAP, paired
t-test on per-animal means with BH-FDR). Positional features excluded.

Main analysis at 48 h without replicate QC (with 6 wells per condition from 3 animals the two-pass
leave-one-out rule removes animal-to-animal variation rather than failed wells; see the README); the
replicate-QC version is logged for comparison. Repeated at every time point for MAP over time.

usage: python -I step3_profile.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script dir
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root (nslc)
from nslc.config import load_config
from common import (MIN_CELLS_PER_WELL, aggregate, compute_map, feature_columns,
                             paired_feature_stats, pca_scores, replicate_qc, select_features, family,
                             named_heatmap_matrix)

CFG = load_config()
OUT = CFG.output("adherent")
META = ["well", "condition", "animal", "replicate"]


def run_profile(cells: pd.DataFrame, feats: list[str], rep_qc: bool = False, mode: str = "within") -> dict:
    w = aggregate(cells, feats, META)
    log = {"wells_total": int(len(w)),
           "wells_low_count": w.loc[w.cell_count < MIN_CELLS_PER_WELL, "well"].tolist()}
    w = w[w.cell_count >= MIN_CELLS_PER_WELL].reset_index(drop=True)
    if rep_qc:
        w, rq = replicate_qc(w)
        log["replicate_qc"] = {k: v for k, v in rq.items() if k != "loo_r_pass1"}
    else:
        log["replicate_qc"] = "not applied"
    log["wells_retained"] = w.groupby("condition").size().to_dict()
    log["wells_retained_by_animal"] = {c: g.groupby("animal").size().to_dict() for c, g in w.groupby("condition")}
    wz, cols, fs = select_features(w, mode=mode)
    log["feature_selection"] = fs
    log["retained_by_family"] = pd.Series([family(c) for c in cols]).value_counts().to_dict()
    m, b = compute_map(wz, cols)
    log["MAP"], log["MAP_random_baseline"] = round(m, 3), round(b, 3)
    st = paired_feature_stats(wz, cols)
    log["n_features_q05"] = int((st.q < 0.05).sum())
    log["n_features_p05"] = int((st.p < 0.05).sum())
    pc, ev = pca_scores(wz, cols)
    log["pc_explained"] = [round(float(e), 3) for e in ev]
    return {"log": log, "w": w, "wz": wz, "cols": cols, "stats": st, "pc": pc}


def main() -> None:
    per = pd.read_csv(OUT / "datasetA_images.csv")
    bad = set(per.loc[per.flag_outlier, "ImageNumber"])
    cells = pd.read_pickle(OUT / "datasetA_cells.pkl")
    cells = cells[~cells.ImageNumber.isin(bad) & ~cells.dead_rule].copy()
    feats = feature_columns(cells)
    summary = {"n_cell_features": len(feats),
               "cell_features_by_family": pd.Series([family(c) for c in feats]).value_counts().to_dict()}

    c48 = cells[cells.time_h == 48]
    summary["cells_48h"] = c48.groupby("condition").size().to_dict()
    summary["cells_48h_by_animal"] = {c: g.groupby("animal").size().to_dict() for c, g in c48.groupby("condition")}
    r = run_profile(c48, feats)                       # chapter: within-condition redundancy, no replicate QC
    summary["profile_48h_cells"] = r["log"]
    # earlier screening-style selection, for the comparison in the text
    summary["profile_48h_screen_rules"] = run_profile(c48, feats, mode="screen")["log"]
    summary["profile_48h_screen_rules_with_replicate_qc"] = run_profile(c48, feats, rep_qc=True, mode="screen")["log"]
    r["stats"].to_csv(OUT / "datasetA_profile48h_stats.tsv", sep="\t", index=False, float_format="%.5g")
    sc = r["wz"][["well", "condition", "animal"]].copy()
    sc["PC1"], sc["PC2"] = r["pc"][:, 0], r["pc"][:, 1]
    sc.to_csv(OUT / "datasetA_profile48h_pca.csv", index=False)
    r["w"].to_pickle(OUT / "datasetA_profile48h_wells.pkl")
    wzn, ncols, labels = named_heatmap_matrix(r["w"])
    wzn[["well", "condition", "animal"] + ncols].to_csv(OUT / "datasetA_profile48h_named_z.csv", index=False)
    # display version for Fig. 5F: each feature standardised across all wells (mean 0, SD 1), so that both
    # conditions are visible; the Z-score to control wells above is what the statistics use
    ws = r["w"][["well", "condition", "animal"] + ncols].copy()
    ws[ncols] = (ws[ncols] - ws[ncols].mean()) / ws[ncols].std(ddof=1)
    ws.to_csv(OUT / "datasetA_profile48h_named_std.csv", index=False)
    nst = paired_feature_stats(wzn, ncols)
    nst["label"] = nst.feature.map(dict(zip(ncols, labels)))
    nst.to_csv(OUT / "datasetA_named_feature_stats_48h.tsv", sep="\t", index=False, float_format="%.5g")
    summary["named_feature_stats_48h"] = nst.round(4).to_dict("records")
    summary["named_features_q05"] = int((nst.q < 0.05).sum())

    over = []
    for t, d in cells.groupby("time_h"):
        for mode in ("within", "screen"):
            rt = run_profile(d, feats, mode=mode)
            over.append({"time_h": float(t), "mode": mode,
                         **{k: rt["log"][k] for k in ("MAP", "MAP_random_baseline", "n_features_q05", "n_features_p05")},
                         "n_features": rt["log"]["feature_selection"]["after_correlation"],
                         "wells": sum(rt["log"]["wells_retained"].values()),
                         "animals_bmp4": len(rt["log"]["wells_retained_by_animal"].get("BMP4", {}))})
    pd.DataFrame(over).to_csv(OUT / "datasetA_profile_map_over_time.csv", index=False)
    summary["map_over_time"] = over
    (OUT / "datasetA_profile_summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "named_feature_stats_48h"}, indent=1, default=str))


if __name__ == "__main__":
    main()
