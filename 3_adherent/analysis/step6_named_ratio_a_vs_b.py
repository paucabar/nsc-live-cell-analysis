"""
Cross-dataset comparison of the NAMED interpretable cell features: log2(BMP4 / Control) of
per-animal means (mean over live cells of each animal), paired by animal, with t-based 95 % CI.

Dataset A (20251124): 48 h, n = 3 animals (dead-cell rule; image sets flagged in step1 excluded).
Dataset B (20260507): day 3, n = 4 animals (all Control/BMP4 monoculture wells, dead-cell rule applied).

Run step1 first. usage: python -I step6_named_ratio_a_vs_b.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script dir
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root (nslc)
from nslc.config import load_config
from common import NAMED_FEATURES, ci95
import step5_replication_dataset_b as B

CFG = load_config()
OUT = CFG.output("adherent")


def ratios(cells: pd.DataFrame, label: str) -> pd.DataFrame:
    rows = []
    for col, name in NAMED_FEATURES.items():
        a = cells.groupby(["animal", "condition"])[col].mean().unstack()
        lr = np.log2(a["BMP4"] / a["Control"]).dropna()
        m, lo, hi, n = ci95(lr)
        rows.append({"dataset": label, "feature": col, "label": name, "log2_ratio": m, "ci_lo": lo,
                     "ci_hi": hi, "n_animals": n, "n_same_sign": int((np.sign(lr) == np.sign(m)).sum()),
                     "per_animal": ";".join(f"{k}:{v:.3f}" for k, v in lr.items())})
    return pd.DataFrame(rows)


def main():
    cb, _, _ = B.load_cells()
    per = pd.read_csv(OUT / "datasetA_images.csv")
    bad = set(per.loc[per.flag_outlier, "ImageNumber"])
    ca = pd.read_pickle(OUT / "datasetA_cells.pkl")
    ca = ca[(ca.time_h == 48) & ~ca.dead_rule & ~ca.ImageNumber.isin(bad)]
    out = pd.concat([ratios(ca, "A (48 h, n = 3)"), ratios(cb, "B (day 3, n = 4)")])
    out.to_csv(OUT / "named_log2_ratio_datasets_A_B.csv", index=False)
    p = out.pivot(index="label", columns="dataset", values="log2_ratio")
    p["same_direction"] = np.sign(p.iloc[:, 0]) == np.sign(p.iloc[:, 1])
    print(out.round(3).to_string())
    print(p.round(3))
    print("concordant:", int(p.same_direction.sum()), "/", len(p),
          " Pearson r:", round(float(np.corrcoef(p.iloc[:, 0], p.iloc[:, 1])[0, 1]), 3))


if __name__ == "__main__":
    main()
