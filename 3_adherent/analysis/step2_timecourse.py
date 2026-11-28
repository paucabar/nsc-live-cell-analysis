"""
Dataset A (20251124): cell counts and morphology over time (0-48 h, every hour), Control vs BMP4.

Aggregation: field -> well (mean over fields) -> animal (mean of the 2 wells) -> condition
(mean and t-based 95 % CI across the 3 animals). Paired BMP4 - Control differences by animal.

Image sets flagged in step1 are excluded. Dead-cell rule (area < 500 px^2 and form factor > 0.80)
applied to all cell readouts. Morphology = per-well mean of per-cell values (as in dataset B).

usage: python -I step2_timecourse.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script dir
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root (nslc)
from nslc.config import load_config
from common import PIXEL_UM, SKEL, bh, ci95, log_ratio_test, paired_diff_ci

CFG = load_config()
OUT = CFG.output("adherent")

MORPH = {
    "cell_area_um2": ("AreaShape_Area", PIXEL_UM ** 2),
    "form_factor": ("AreaShape_FormFactor", 1.0),
    "branch_ends": (SKEL["ends"], 1.0),
    "skeleton_length_um": (SKEL["length"], PIXEL_UM),
}
GROUP = ["well", "animal", "condition", "time_h"]


def main() -> None:
    per = pd.read_csv(OUT / "datasetA_images.csv")
    cells = pd.read_pickle(OUT / "datasetA_cells.pkl")
    bad = set(per.loc[per.flag_outlier, "ImageNumber"])
    keep_img = per[~per.flag_outlier]
    cells = cells[~cells.ImageNumber.isin(bad) & ~cells.dead_rule]

    # cells per field -> well
    w_cnt = keep_img.groupby(GROUP)["cells_live"].mean().rename("value").reset_index().assign(readout="cells_per_field")
    rows = [w_cnt]
    for k, (col, sc) in MORPH.items():
        m = cells.groupby(GROUP)[col].mean() * sc
        rows.append(m.rename("value").reset_index().assign(readout=k))
    w_long = pd.concat(rows, ignore_index=True)
    w_long.to_csv(OUT / "datasetA_timecourse_per_well.csv", index=False)

    a = w_long.groupby(["readout", "animal", "condition", "time_h"])["value"].mean().reset_index()
    a.to_csv(OUT / "datasetA_timecourse_per_animal.csv", index=False)

    summ = []
    for (r, c, t), gg in a.groupby(["readout", "condition", "time_h"]):
        m, lo, hi, n = ci95(gg["value"])
        summ.append({"readout": r, "condition": c, "time_h": t, "mean": m, "ci_lo": lo, "ci_hi": hi, "n_animals": n})
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT / "datasetA_timecourse_summary.csv", index=False)

    diffs = []
    for (r, t), gg in a.groupby(["readout", "time_h"]):
        p = gg.pivot(index="animal", columns="condition", values="value")
        if {"Control", "BMP4"} <= set(p.columns):
            diffs.append({"readout": r, "time_h": t} | paired_diff_ci(p["Control"], p["BMP4"]))
    diffs = pd.DataFrame(diffs)
    diffs.to_csv(OUT / "datasetA_timecourse_paired_diff.csv", index=False)

    # Ratio paired t-test (log scale) for the four targeted features, BH across the four at each time point
    lr = []
    for t, gt in a[a.readout.isin(MORPH)].groupby("time_h"):
        rows = []
        for r, gg in gt.groupby("readout"):
            p = gg.pivot(index="animal", columns="condition", values="value")
            rows.append({"readout": r, "time_h": t} | log_ratio_test(p["Control"], p["BMP4"]))
        rows = pd.DataFrame(rows)
        rows["q_bh_4features"] = bh(rows["p_log"].values)
        lr.append(rows)
    lr = pd.concat(lr, ignore_index=True)
    lr.to_csv(OUT / "datasetA_targeted_log_ratio.csv", index=False)

    info = {"image_sets_used": int(len(keep_img)), "image_sets_excluded": int(len(bad)),
            "live_cells_used": int(len(cells)),
            "live_cells_by_condition_time": cells.groupby(["condition", "time_h"]).size().unstack(0).to_dict()}
    (OUT / "datasetA_timecourse_info.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")

    pd.set_option("display.width", 220)
    summ["txt"] = summ.apply(lambda r: f"{r['mean']:.3g} [{r.ci_lo:.3g},{r.ci_hi:.3g}]", axis=1)
    print(summ.pivot_table(index=["readout", "time_h"], columns="condition", values="txt", aggfunc="first").to_string())
    print(diffs[["readout", "time_h", "control_mean", "bmp4_mean", "pct_change", "diff_ci_lo", "diff_ci_hi",
                 "p_paired_t", "n_animals_same_direction"]].round(3).to_string())
    print(json.dumps(info, default=str)[:400])


if __name__ == "__main__":
    main()
