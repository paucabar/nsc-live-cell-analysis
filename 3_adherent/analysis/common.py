"""
Shared helpers for the adherent-NSC analyses of the NeuroMethods chapter (Section 3).

Two datasets (both Incucyte S3, 20x, phase contrast; cells segmented with the same fine-tuned
Cellpose-SAM model inside CellProfiler), named as in the chapter:
  A  20251124 (main), 0-48 h every hour, 3 animals, 9 fields/well (phase contrast only is analysed)
  B  20260507 (replication), day 3, 4 animals, 4 fields/well (Control and BMP4 monoculture wells only)

The profiling logic (dead-cell filter, per-well aggregation, two-pass replicate QC, Z-score to
Control, NaN/variance/reproducibility/correlation feature filters, MAP, paired t-test on per-animal
means with BH-FDR) follows the original lab profiling scripts. Positional descriptors (object centre, bounding box,
orientation) are always excluded. Nuclear-dye intensity features are never used.

Statistics: replicate = animal. Wells are averaged within animal first. Error bands/bars are
t-based 95 % confidence intervals across animals (not SEM).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy import stats as sstats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

PIXEL_UM = 0.62  # nominal Incucyte S3 20x pixel size; not stored in the TIFFs (to confirm)

# Okabe-Ito
OI = {"blue": "#0072B2", "vermillion": "#D55E00", "orange": "#E69F00", "skyblue": "#56B4E9",
      "green": "#009E73", "yellow": "#F0E442", "purple": "#CC79A7", "black": "#000000",
      "grey": "#7f7f7f"}
COLORS = {"Control": OI["blue"], "BMP4": OI["vermillion"]}

# Cell-level QC (original profiling scripts): small AND round objects = dead/dying cells
DEAD_CELL_MAX_AREA = 500        # px^2
DEAD_CELL_MIN_FORM_FACTOR = 0.80
MIN_CELLS_PER_WELL = 10
REPLICATE_QC_N_PCS = 20
REPLICATE_QC_PCT = 10
MAX_NAN_FRAC = 0.20
MIN_VARIANCE = 1e-6
MAX_WITHIN_COND_SD = 2.0
SKELETON_MAX_SD = 3.0
MAX_CORR = 0.90

SKEL = {
    "ends": "ObjectSkeleton_NumberBranchEnds_SkeletonImage",
    "nontrunk": "ObjectSkeleton_NumberNonTrunkBranches_SkeletonImage",
    "trunks": "ObjectSkeleton_NumberTrunks_SkeletonImage",
    "length": "ObjectSkeleton_TotalObjectSkeletonLength_SkeletonImage",
}
FEATURE_PREFIXES = ("AreaShape_", "Texture_", "ObjectSkeleton_")
# Features that describe where a cell sits in the field (centre, bounding box, raw spatial
# moments, which scale with the centroid coordinates) or how it is oriented in the image
# (orientation angle; central/normalised moments and inertia-tensor components, which change
# when the same cell is rotated). None describes cell shape independently of position/rotation,
# so all are excluded from profiles. Rotation-invariant summaries (Hu moments, inertia-tensor
# eigenvalues, Zernike magnitudes) are kept.
POSITIONAL = re.compile(r"^AreaShape_(Center_[XYZ]|BoundingBoxM(in|ax)imum_[XYZ]|Orientation|SpatialMoment_\d_\d)$")
ORIENTATION_DEPENDENT = re.compile(r"^AreaShape_(CentralMoment_\d_\d|NormalizedMoment_\d_\d|InertiaTensor_\d_\d)$")
# v1 of Fig. 5 excluded only centre, bounding box and orientation
POSITIONAL_V1 = re.compile(r"^AreaShape_(Center_[XYZ]|BoundingBoxM(in|ax)imum_[XYZ]|Orientation)$")

# Named, interpretable cell features used for targeted analyses and the compact heatmap.
NAMED_FEATURES = {
    "AreaShape_Area": "Area",
    "AreaShape_Perimeter": "Perimeter",
    "AreaShape_MaxFeretDiameter": "Max Feret diameter",
    "AreaShape_MinFeretDiameter": "Min Feret diameter",
    "AreaShape_MajorAxisLength": "Major axis length",
    "AreaShape_MinorAxisLength": "Minor axis length",
    "AreaShape_FormFactor": "Form factor",
    "AreaShape_Solidity": "Solidity",
    "AreaShape_Eccentricity": "Eccentricity",
    "AreaShape_Extent": "Extent",
    "AreaShape_Compactness": "Compactness",
    "AreaShape_MeanRadius": "Mean radius",
    "AreaShape_MaximumRadius": "Maximum radius",
    SKEL["ends"]: "Branch ends",
    SKEL["nontrunk"]: "Non-trunk branches",
    SKEL["trunks"]: "Trunks",
    SKEL["length"]: "Skeleton length",
}

RC_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "svg.fonttype": "none",
}


# ── Statistics ────────────────────────────────────────────────────────────────

def ci95(x) -> tuple[float, float, float, int]:
    """Mean and t-based 95 % CI half-width across replicates. Returns (mean, lo, hi, n)."""
    x = np.asarray(pd.Series(x).dropna(), float)
    n = len(x)
    if n == 0:
        return np.nan, np.nan, np.nan, 0
    m = x.mean()
    if n < 2:
        return m, np.nan, np.nan, n
    h = sstats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return m, m - h, m + h, n


def log_ratio_test(control: pd.Series, treat: pd.Series) -> dict:
    """Ratio paired t-test: one-sample t-test of per-animal log2(treat/control) against 0.

    Returns the geometric mean fold change with its 95 % CI (back-transformed), p, n and the number of
    animals changing in the direction of the mean. Inputs are per-animal means indexed by animal.
    """
    idx = control.index.intersection(treat.index)
    lr = np.log2(treat.loc[idx].astype(float) / control.loc[idx].astype(float)).dropna()
    m, lo, hi, n = ci95(lr)
    p = float(sstats.ttest_1samp(lr, 0).pvalue) if n > 1 else np.nan
    return {"fold_change": 2 ** m, "fc_ci_lo": 2 ** lo, "fc_ci_hi": 2 ** hi, "p_log": p, "n_animals": n,
            "n_same_direction": int((np.sign(lr) == np.sign(m)).sum())}


def summarise_animals(df: pd.DataFrame, value: str, by: list[str]) -> pd.DataFrame:
    """df has one row per animal (and per `by` group); returns mean, CI and n per group."""
    rows = []
    for k, g in df.groupby(by):
        m, lo, hi, n = ci95(g[value])
        k = k if isinstance(k, tuple) else (k,)
        rows.append(dict(zip(by, k)) | {"mean": m, "ci_lo": lo, "ci_hi": hi, "n_animals": n})
    return pd.DataFrame(rows)


def bh(p) -> np.ndarray:
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    order = np.argsort(pv)
    q = pv[order] * len(pv) / (np.arange(len(pv)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    tmp = np.empty_like(pv)
    tmp[order] = np.minimum(q, 1)
    out[ok] = tmp
    return out


def paired_diff_ci(a: pd.Series, b: pd.Series) -> dict:
    """Paired (by animal) BMP4 - Control difference: mean, 95 % CI, paired t p."""
    idx = a.dropna().index.intersection(b.dropna().index)
    d = (b[idx] - a[idx]).values
    m, lo, hi, n = ci95(d)
    p = float(sstats.ttest_rel(b[idx], a[idx]).pvalue) if n >= 2 else np.nan
    return {"control_mean": float(a[idx].mean()), "bmp4_mean": float(b[idx].mean()),
            "diff": m, "diff_ci_lo": lo, "diff_ci_hi": hi,
            "pct_change": float(100 * (b[idx].mean() / a[idx].mean() - 1)) if a[idx].mean() else np.nan,
            "p_paired_t": p, "n_pairs": n,
            "n_animals_same_direction": int((np.sign(d) == np.sign(m)).sum())}


# ── Profiling (logic of the original profiling scripts; positional features excluded) ──

def is_excluded(col: str, strict: bool = True) -> bool:
    base = col.split("__")[0]
    if not strict:
        return bool(POSITIONAL_V1.match(base))
    return bool(POSITIONAL.match(base) or ORIENTATION_DEPENDENT.match(base))


def feature_columns(df: pd.DataFrame, strict: bool = True) -> list[str]:
    return [c for c in df.columns if c.startswith(FEATURE_PREFIXES) and not is_excluded(c, strict)]


def family(col: str) -> str:
    base = col.split("__")[0]
    if "Zernike" in base:
        return "Zernike"
    return {"AreaShape": "Size/shape", "Texture": "Texture", "ObjectSkeleton": "Skeleton"}[base.split("_")[0]]


def dead_cell_mask(df: pd.DataFrame) -> pd.Series:
    return (df["AreaShape_Area"] < DEAD_CELL_MAX_AREA) & (df["AreaShape_FormFactor"] > DEAD_CELL_MIN_FORM_FACTOR)


def aggregate(df: pd.DataFrame, feats: list[str], meta: list[str]) -> pd.DataFrame:
    """Per-well mean, median and SD of each cell feature (+ cell_count)."""
    parts = []
    g = df.groupby(meta)
    for stat in ("mean", "median", "std"):
        a = g[feats].agg(stat)
        a.columns = [f"{c}__{'sd' if stat == 'std' else stat}" for c in feats]
        parts.append(a)
    w = pd.concat(parts, axis=1)
    w["cell_count"] = g.size()
    return w.reset_index()


def _loo_r(w: pd.DataFrame, cols: list[str]) -> np.ndarray:
    X = StandardScaler().fit_transform(w[cols].values.astype(float))
    n = min(REPLICATE_QC_N_PCS, X.shape[0] - 1, X.shape[1])
    pcs = PCA(n_components=n).fit_transform(X)
    cond = w["condition"].values
    r = []
    for i in range(len(cond)):
        peers = np.where(cond == cond[i])[0]
        peers = peers[peers != i]
        r.append(np.corrcoef(pcs[i], pcs[peers].mean(0))[0, 1] if len(peers) else np.nan)
    return np.array(r)


def replicate_qc(w: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Two-pass leave-one-out Pearson r in PCA space; fixed threshold T1 from pass 1."""
    fc = [c for c in w.columns if c.startswith(FEATURE_PREFIXES)]
    cols = [c for c in fc if w[c].notna().all()]
    r1 = _loo_r(w, cols)
    t1 = float(np.nanpercentile(r1, REPLICATE_QC_PCT))
    ex1 = w.loc[r1 < t1, "well"].tolist()
    keep = w[r1 >= t1].reset_index(drop=True)
    r2 = _loo_r(keep, cols)
    ex2 = keep.loc[r2 < t1, "well"].tolist()
    keep = keep[r2 >= t1].reset_index(drop=True)
    return keep, {"T1": round(t1, 3), "excluded_pass1": ex1, "excluded_pass2": ex2,
                  "loo_r_pass1": dict(zip(w["well"], np.round(r1, 3)))}


def zscore_to_control(w: pd.DataFrame, cols: list[str], control: str = "Control") -> pd.DataFrame:
    w = w.copy()
    ctrl = w["condition"] == control
    mu, sd = w.loc[ctrl, cols].mean(), w.loc[ctrl, cols].std(ddof=1)
    for c in cols:
        w[c] = (w[c] - mu[c]) / sd[c] if sd[c] > 1e-10 else w[c] - mu[c]
    w[cols] = w[cols].replace([np.inf, -np.inf], np.nan)
    return w


def select_features(w: pd.DataFrame, control: str = "Control", mode: str = "within") -> tuple[pd.DataFrame, list[str], dict]:
    """Feature selection for well profiles.

    mode="within" (default, used in the chapter): drop missing/invariant features, then remove redundant
    features with correlations computed WITHIN each condition (well values minus their condition mean), so
    that redundancy is not confused with a shared response to the treatment. No reproducibility filter.
    mode="screen": the original screening-style rules, kept for comparison: reproducibility filter (max
    within-condition SD in control-SD units) and correlations computed across all wells. With two conditions
    and few wells, both rules remove the features the treatment changes most (see chapter Note on feature
    selection in small designs).
    """
    cols = [c for c in w.columns if c.startswith(FEATURE_PREFIXES)]
    log = {"mode": mode, "n_aggregated": len(cols)}
    nan_frac, var = w[cols].isna().mean(), w[cols].var()
    cols = [c for c in cols if nan_frac[c] <= MAX_NAN_FRAC and var[c] >= MIN_VARIANCE]
    log["after_nan_variance"] = len(cols)
    wz = zscore_to_control(w, cols, control)
    if mode == "screen":
        max_sd = wz.groupby("condition")[cols].std(ddof=1).max()
        cols = [c for c in cols
                if max_sd[c] <= (SKELETON_MAX_SD if c.startswith("ObjectSkeleton_") else MAX_WITHIN_COND_SD)]
        log["after_reproducibility"] = len(cols)
        X = wz[cols].fillna(wz[cols].mean()).values
    else:
        log["after_reproducibility"] = "not applied"
        R = wz[cols] - wz.groupby("condition")[cols].transform("mean")
        X = R.fillna(0).values
    corr = np.abs(np.corrcoef(X.T))
    np.fill_diagonal(corr, 0)
    mean_corr = corr.sum(1) / max(len(cols) - 1, 1)
    drop: set[int] = set()
    for i in range(len(cols)):
        if i in drop:
            continue
        for j in range(i + 1, len(cols)):
            if j in drop:
                continue
            if corr[i, j] > MAX_CORR:
                if mean_corr[i] >= mean_corr[j]:
                    drop.add(i)
                    break
                drop.add(j)
    cols = [c for k, c in enumerate(cols) if k not in drop]
    log["after_correlation"] = len(cols)
    log["final_by_family"] = pd.Series([family(c) for c in cols]).value_counts().to_dict()
    return wz, cols, log


def compute_map(wz: pd.DataFrame, cols: list[str]) -> tuple[float, float]:
    """Mean average precision of retrieving same-condition wells (Pearson similarity)."""
    X = wz[cols].fillna(0).values
    Xc = X - X.mean(1, keepdims=True)
    nrm = np.linalg.norm(Xc, axis=1, keepdims=True)
    Xc /= np.where(nrm < 1e-12, 1, nrm)
    sim = Xc @ Xc.T
    cond = wz["condition"].values
    aps, base = [], []
    for i in range(len(X)):
        idx = np.r_[0:i, i + 1:len(X)]
        rel = (cond[idx] == cond[i]).astype(int)
        rel = rel[np.argsort(-sim[i, idx])]
        hits = np.cumsum(rel)
        aps.append((hits[rel == 1] / (np.where(rel == 1)[0] + 1)).mean())
        base.append(rel.mean())
    return float(np.mean(aps)), float(np.mean(base))


def paired_feature_stats(wz: pd.DataFrame, cols: list[str], control="Control", treat="BMP4",
                         animal="animal") -> pd.DataFrame:
    """Paired t-test on per-animal means of Z-scored well profiles; BH-FDR across features."""
    s = wz.groupby([animal, "condition"])[cols].mean().reset_index()
    a = s[s.condition == control].set_index(animal)
    b = s[s.condition == treat].set_index(animal)
    idx = a.index.intersection(b.index)
    rows = []
    for c in cols:
        p = sstats.ttest_rel(b.loc[idx, c], a.loc[idx, c]).pvalue
        rows.append({"feature": c, "mean_diff_z": float((b.loc[idx, c] - a.loc[idx, c]).mean()),
                     "p": float(p)})
    st = pd.DataFrame(rows)
    st["q"] = bh(st["p"].values)
    return st.sort_values("p").reset_index(drop=True)


def pca_scores(wz: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    X = StandardScaler().fit_transform(wz[cols].fillna(0).values)
    pca = PCA(n_components=2).fit(X)
    return pca.transform(X), pca.explained_variance_ratio_


def named_heatmap_matrix(w: pd.DataFrame, named: dict[str, str] = NAMED_FEATURES,
                         stats=("mean",), control="Control") -> tuple[pd.DataFrame, list[str], list[str]]:
    """Z-score (to Control wells) of the named interpretable features, computed directly on the
    aggregated well table (independent of the redundancy filter, which may drop named features
    in favour of correlated, less interpretable ones)."""
    cols = [f"{c}__{s}" for c in named for s in stats if f"{c}__{s}" in w.columns]
    wz = zscore_to_control(w, cols, control)
    labels = [named[c.split("__")[0]] + ("" if c.endswith("__mean") else f" ({c.split('__')[1].replace('sd', 'SD')})")
              for c in cols]
    return wz, cols, labels


def save_fig(fig, stem) -> list[str]:
    paths = []
    for ext in ("png", "pdf", "svg"):
        p = f"{stem}.{ext}"
        fig.savefig(p, dpi=600 if ext == "png" else None)
        paths.append(p)
    return paths
