"""
Dataset A (20251124, 20x phase contrast, 0-48 h every hour): load the CellProfiler tables
of the phase-only pipeline, join the plate map, apply cell-level QC, and flag outlier image sets
using phase-derived information only.

Inputs (data record, read only):
  adherent/20251124/cellprofiler/hourly/batch*/measurements/NSC_20251124_{Image,CellposeObjects,SeedObjects}.csv
  adherent/20251124/plate_map.csv
Outputs (<output_root>/adherent/):
  datasetA_cells.pkl   all cells (all features, skeleton joined, dead-cell flag)
  datasetA_images.csv  per-image counts and outlier flags
  datasetA_qc.json     QC summary

Excluded image sets: phase image out of focus, from CellProfiler MeasureImageQuality
(ImageQuality_LocalFocusScore_PC_20): robust z of log(local focus score) within the time point
< -3.5 (median / MAD; confirmed visually). step0_focus_laplacian.py (variance of the Laplacian) is an
independent cross-check that flags the same image sets (6-hourly subset). Fields with few cells or
unusual counts are reported (flag_few_cells, robust_z_cells) but not excluded: in focus, they are
sparse fields, not technical failures, and they contribute few cells to the per-well means.

usage: python -I step1_load_qc.py [measurements_dir ...]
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
from common import SKEL, dead_cell_mask

CFG = load_config()
OUT = CFG.output("adherent")
ALL = CFG.data / "adherent" / "20251124" / "cellprofiler"
# default: the four batches of the hourly time course (0-48 h, 5,292 image sets)
MEAS_DIRS = sorted(ALL.glob("hourly/batch*/measurements"))
PLATE = CFG.data / "adherent" / "20251124" / "plate_map.csv"
ROBUST_Z_MAX = 3.5
FOCUS = "ImageQuality_LocalFocusScore_PC_20"
MIN_CELLS = 5


def add_meta(df: pd.DataFrame, pm: pd.DataFrame) -> pd.DataFrame:
    df = df.loc[:, ~df.columns.str.endswith(".1")]
    df = df.merge(pm, left_on="Metadata_Well", right_on="well", how="left")
    minute = df["Metadata_Minute"] if "Metadata_Minute" in df.columns else 0
    df["time_h"] = df["Metadata_Day"] * 24 + df["Metadata_Hour"] + minute / 60
    df["field"] = df["Metadata_Well"] + "_" + df["Metadata_FOV"].astype(str)
    return df


def main() -> None:
    dirs = [Path(a) for a in sys.argv[1:]] or [d for d in MEAS_DIRS if (d / "NSC_20251124_Image.csv").exists()]
    OUT.mkdir(parents=True, exist_ok=True)
    pm = pd.read_csv(PLATE).rename(columns={"sample": "animal"})
    qc: dict = {"measurements_dirs": [str(d) for d in dirs]}

    # Each CellProfiler run numbers its image sets from 1, so batches run in parallel are given an offset
    # (100,000 x batch index) to keep ImageNumber unique after merging.
    imgs, cell_tabs = [], []
    for k, meas in enumerate(dirs):
        off = 100_000 * k
        im = pd.read_csv(meas / "NSC_20251124_Image.csv")
        ce = pd.read_csv(meas / "NSC_20251124_CellposeObjects.csv", low_memory=False)
        # Drop nucleus-derived columns if the tables come from the earlier phase + nucleus pipeline
        ce = ce.loc[:, ~ce.columns.str.startswith(("Children_", "Mean_Nuclei_", "Math_"))]
        sd = pd.read_csv(meas / "NSC_20251124_SeedObjects.csv", usecols=["ImageNumber", "ObjectNumber"] + list(SKEL.values()))
        ce = ce.merge(sd, on=["ImageNumber", "ObjectNumber"], how="left")
        im["ImageNumber"] += off; ce["ImageNumber"] += off
        im["batch"] = ce["batch"] = str(meas.parent.relative_to(meas.parent.parent.parent))
        imgs.append(im); cell_tabs.append(ce)
    img = add_meta(pd.concat(imgs, ignore_index=True), pm)
    cells = add_meta(pd.concat(cell_tabs, ignore_index=True), pm)
    dup = img.duplicated(["field", "time_h"]).sum()
    assert dup == 0, f"{dup} image sets appear in more than one batch"

    qc["image_sets"] = int(len(img))
    qc["image_sets_per_time"] = img.groupby("time_h").size().to_dict()
    qc["cells_raw"] = int(len(cells))

    cells["dead_rule"] = dead_cell_mask(cells)
    qc["dead_rule_removed_by_time_condition"] = (
        cells.groupby(["condition", "time_h"])["dead_rule"].mean().round(3).unstack().to_dict("index"))

    live = cells[~cells.dead_rule]
    per = img[["ImageNumber", "well", "animal", "condition", "replicate", "time_h", "field",
               "Count_CellposeObjects", FOCUS]].copy()
    per = per.merge(live.groupby("ImageNumber").size().rename("cells_live"), on="ImageNumber", how="left")
    per["cells_live"] = per["cells_live"].fillna(0)

    per["log_cells"] = np.log1p(per.cells_live)
    g = per.groupby(["condition", "time_h"])["log_cells"]
    mad = g.transform(lambda s: np.median(np.abs(s - s.median())) * 1.4826)
    per["robust_z_cells"] = (per.log_cells - g.transform("median")) / mad.replace(0, np.nan)
    per["flag_few_cells"] = per.Count_CellposeObjects < MIN_CELLS
    per["flag_count_outlier"] = per.robust_z_cells.abs() > ROBUST_Z_MAX
    lf = np.log(per[FOCUS])
    gf = lf.groupby(per.time_h)
    madf = gf.transform(lambda s: np.median(np.abs(s - s.median())) * 1.4826)
    per["focus_z"] = (lf - gf.transform("median")) / madf
    per["flag_focus"] = per.focus_z < -ROBUST_Z_MAX
    per["flag_outlier"] = per.flag_focus
    qc["flagged_image_sets"] = per.loc[per.flag_outlier, ["well", "field", "time_h", "Count_CellposeObjects",
                                                          "cells_live", "focus_z"]].round(2).to_dict("records")
    qc["few_or_unusual_count_not_excluded"] = per.loc[(per.flag_few_cells | per.flag_count_outlier) & ~per.flag_outlier,
        ["field", "time_h", "cells_live", "robust_z_cells", "focus_z"]].round(2).to_dict("records")
    qc["n_flagged"] = int(per.flag_outlier.sum())
    per.drop(columns="log_cells").to_csv(OUT / "datasetA_images.csv", index=False)

    cells.to_pickle(OUT / "datasetA_cells.pkl")
    (OUT / "datasetA_qc.json").write_text(json.dumps(qc, indent=1, default=str), encoding="utf-8")
    print(json.dumps(qc, indent=1, default=str))


if __name__ == "__main__":
    main()
