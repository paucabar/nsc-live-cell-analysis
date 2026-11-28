"""
Dataset B (20260507, replication; phase only, day 3; Control and BMP4 monoculture wells; 4 animals x
4 wells x 4 fields): targeted and profile analysis with

  * the stricter exclusion of non-shape descriptors (centre, bounding box, orientation AND raw
    spatial moments, central/normalised moments and inertia-tensor components; see
    common.POSITIONAL / ORIENTATION_DEPENDENT), plus a less strict exclusion for comparison;
  * replicate QC as in the original approach (primary) and without it (sensitivity);
  * a compact heatmap matrix of NAMED interpretable features (mean per well, Z-scored to Control).

Inputs (data record): adherent/20260507/measurements_d3/MyCellProfilerExpt_*.csv, adherent/20260507/plate_map.csv
Outputs in <output_root>/adherent/ (datasetB_*).

usage: python -I step5_replication_dataset_b.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script dir
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root (nslc)
from nslc.config import load_config
from common import (bh, log_ratio_test, MIN_CELLS_PER_WELL, NAMED_FEATURES, PIXEL_UM, SKEL, aggregate, compute_map,
                             dead_cell_mask, family, feature_columns, named_heatmap_matrix, paired_diff_ci,
                             paired_feature_stats, pca_scores, replicate_qc, select_features)

CFG = load_config()
OUT = CFG.output("adherent")
EXP = CFG.data / "adherent" / "20260507"
COND = {"NSC Control": "Control", "NSC + BMP4": "BMP4"}
META = ["well", "condition", "animal", "replicate"]


def load_cells() -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    mdir = EXP / "measurements_d3"
    cp = pd.read_csv(mdir / "MyCellProfilerExpt_CellposeObjects.csv", low_memory=False)
    seed = pd.read_csv(mdir / "MyCellProfilerExpt_SeedObjects.csv",
                       usecols=["ImageNumber", "ObjectNumber"] + list(SKEL.values()))
    img = pd.read_csv(mdir / "MyCellProfilerExpt_Image.csv",
                      usecols=["ImageNumber", "Count_CellposeObjects", "Metadata_Well", "Metadata_FOV"])
    pm = pd.read_csv(EXP / "plate_map.csv")
    pm = pm[pm.condition.isin(COND)].assign(condition=lambda d: d.condition.map(COND)).rename(columns={"sample": "animal"})
    df = cp.merge(seed, on=["ImageNumber", "ObjectNumber"], how="left")
    df = df.merge(pm, left_on="Metadata_Well", right_on="well")
    log = {"cells_raw": df.groupby("condition").size().to_dict()}
    img = img.merge(pm, left_on="Metadata_Well", right_on="well")
    zero = set(img.loc[img.Count_CellposeObjects == 0, "ImageNumber"])
    log["fields_total"] = int(len(img))
    log["fields_zero_cells"] = int(len(zero))
    log["cells_per_field_by_condition"] = img.groupby("condition").Count_CellposeObjects.describe().round(1).to_dict("index")
    df = df[~df.ImageNumber.isin(zero)]
    dead = dead_cell_mask(df)
    log["dead_rule_removed"] = dead.groupby(df.condition).sum().astype(int).to_dict()
    log["dead_rule_removed_frac"] = dead.groupby(df.condition).mean().round(3).to_dict()
    df = df[~dead].copy()
    log["cells_after_qc"] = df.groupby("condition").size().to_dict()
    log["cells_after_qc_by_animal"] = {c: g.groupby("animal").size().to_dict() for c, g in df.groupby("condition")}
    return df, log, img


def profile(cells, feats, rep_qc=True, mode="within"):
    w = aggregate(cells, feats, META)
    log = {"wells_total": int(len(w)),
           "wells_low_count": w.loc[w.cell_count < MIN_CELLS_PER_WELL, ["well", "condition", "cell_count"]].to_dict("records")}
    w = w[w.cell_count >= MIN_CELLS_PER_WELL].reset_index(drop=True)
    if rep_qc:
        w, rq = replicate_qc(w)
        log["replicate_qc"] = {k: v for k, v in rq.items() if k != "loo_r_pass1"}
    log["wells_retained"] = w.groupby("condition").size().to_dict()
    log["wells_retained_by_animal"] = {c: g.groupby("animal").size().to_dict() for c, g in w.groupby("condition")}
    wz, cols, fs = select_features(w, mode=mode)
    log["feature_selection"] = fs
    m, b = compute_map(wz, cols)
    log["MAP"], log["MAP_random_baseline"] = round(m, 3), round(b, 3)
    st = paired_feature_stats(wz, cols)
    log["n_features_q05"] = int((st.q < 0.05).sum())
    log["n_features_p05"] = int((st.p < 0.05).sum())
    pc, ev = pca_scores(wz, cols)
    log["pc_explained"] = [round(float(e), 3) for e in ev]
    return {"log": log, "w": w, "wz": wz, "cols": cols, "stats": st, "pc": pc}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cells, log, img = load_cells()
    feats = feature_columns(cells, strict=True)
    feats_v1 = feature_columns(cells, strict=False)
    log["n_cell_features"] = len(feats)
    log["n_cell_features_v1_exclusion"] = len(feats_v1)
    log["cell_features_by_family"] = pd.Series([family(c) for c in feats]).value_counts().to_dict()

    # Targeted features: per-animal mean of per-cell values (as Fig. 5 v1 panel C)
    spec = {"cell_area_um2": ("AreaShape_Area", PIXEL_UM ** 2), "form_factor": ("AreaShape_FormFactor", 1),
            "branch_ends": (SKEL["ends"], 1), "skeleton_length_um": (SKEL["length"], PIXEL_UM)}
    tgt, per_animal = {}, []
    for k, (col, sc) in spec.items():
        a = cells.groupby(["animal", "condition"])[col].mean().unstack() * sc
        tgt[k] = {kk: (round(v, 4) if isinstance(v, float) else v)
                  for kk, v in paired_diff_ci(a["Control"], a["BMP4"]).items()}
        tgt[k]["log_ratio"] = {kk: (round(v, 4) if isinstance(v, float) else v)
                               for kk, v in log_ratio_test(a["Control"], a["BMP4"]).items()}
        per_animal.append(a.reset_index().assign(readout=k))
        # sensitivity: per-well mean first, then animal (wells as technical replicates)
        aw = (cells.groupby(["well", "animal", "condition"])[col].mean() * sc).groupby(["animal", "condition"]).mean().unstack()
        tgt[k]["via_well_means"] = {kk: (round(v, 4) if isinstance(v, float) else v)
                                    for kk, v in paired_diff_ci(aw["Control"], aw["BMP4"]).items()}
    log["targeted_per_animal"] = tgt
    pd.concat(per_animal).to_csv(OUT / "datasetB_targeted_per_animal.csv", index=False)

    # Profiles
    pv = [x["log_ratio"]["p_log"] for x in tgt.values()]
    for k, q in zip(tgt, bh(np.array(pv))):
        tgt[k]["log_ratio"]["q_bh_4features"] = round(float(q), 4)
    # Chapter profile: no replicate QC, redundancy judged within condition (select_features mode="within").
    r = profile(cells, feats, rep_qc=False, mode="within")
    log["profile_chapter"] = r["log"]
    # Earlier screening-style rules, kept for comparison
    log["profile_strict_repqc"] = profile(cells, feats, rep_qc=True, mode="screen")["log"]
    log["profile_strict_norepqc"] = profile(cells, feats, rep_qc=False, mode="screen")["log"]
    log["profile_v1exclusion_repqc"] = profile(cells, feats_v1, rep_qc=True, mode="screen")["log"]
    r["stats"].to_csv(OUT / "datasetB_profile_stats.tsv", sep="\t", index=False, float_format="%.5g")
    sc = r["wz"][["well", "condition", "animal"]].copy()
    sc["PC1"], sc["PC2"] = r["pc"][:, 0], r["pc"][:, 1]
    sc.to_csv(OUT / "datasetB_profile_pca.csv", index=False)
    r["w"].to_pickle(OUT / "datasetB_profile_wells.pkl")
    wzn, ncols, labels = named_heatmap_matrix(r["w"])
    wzn[["well", "condition", "animal"] + ncols].to_csv(OUT / "datasetB_profile_named_z.csv", index=False)
    # named-feature paired stats (per-animal means of Z-scored well means), BH across named features
    nst = paired_feature_stats(wzn, ncols)
    nst["label"] = nst.feature.map(dict(zip(ncols, labels)))
    nst.to_csv(OUT / "datasetB_named_feature_stats.tsv", sep="\t", index=False, float_format="%.5g")
    log["named_feature_stats"] = nst.round(4).to_dict("records")

    (OUT / "datasetB_summary.json").write_text(json.dumps(log, indent=1, default=str), encoding="utf-8")
    print(json.dumps(log, indent=1, default=str))


if __name__ == "__main__":
    main()
