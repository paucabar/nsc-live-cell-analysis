"""Classical neurosphere segmentation baselines on the same well-based split as the DL benchmark (CPU, base env).

1. threshold         : phase-contrast texture (local standard deviation) -> Otsu threshold -> fill holes ->
                       opening -> size filter -> distance-transform watershed to split touching spheres.
                       Free parameters (texture window, opening radius) are chosen on the TRAINING images only.
2. pixel_classifier  : ilastik-style random forest on multi-scale filter features (Gaussian, LoG, gradient
                       magnitude, structure-tensor and Hessian eigenvalues; sigmas 0.7-10 px) with 3 classes:
                       background / sphere interior / sphere boundary. The dense instance annotations are turned
                       into these classes (a shortcut vs. sparse ilastik scribbles -> a best case for the method).
                       Instances = connected interior regions, grown back into the sphere mask by watershed.
Scores: per-image TP/FP/FN at IoU 0.50-0.90 (Hungarian matching), same CSV format as the DL benchmarks.
"""
import os, glob, sys
import numpy as np, tifffile
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from skimage import filters, morphology, feature, segmentation, measure
from sklearn.ensemble import RandomForestClassifier
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import data_dir, out, row, write_rows

DATA = data_dir("sphere")
THR = np.round(np.arange(0.5, 0.91, 0.05), 2)
rng = np.random.default_rng(0)

def load(split):
    fs = sorted(glob.glob(os.path.join(DATA, split, "*_img.tif")))
    return fs, [tifffile.imread(f).astype(np.float32) for f in fs], [tifffile.imread(f.replace("_img", "_masks")) for f in fs]

def norm(im):
    lo, hi = np.percentile(im, [1, 99.8]); return np.clip((im - lo) / max(hi - lo, 1e-6), 0, 1)

def match_counts(gt, pr):
    """TP/FP/FN at each IoU threshold with one-to-one Hungarian matching."""
    g_ids, p_ids = np.unique(gt)[1:], np.unique(pr)[1:]
    if len(g_ids) == 0 or len(p_ids) == 0:
        return [(0, len(p_ids), len(g_ids))] * len(THR)
    g = np.searchsorted(np.r_[0, g_ids], gt); p = np.searchsorted(np.r_[0, p_ids], pr)
    inter = np.bincount(g.ravel() * (len(p_ids) + 1) + p.ravel(), minlength=(len(g_ids) + 1) * (len(p_ids) + 1))
    inter = inter.reshape(len(g_ids) + 1, len(p_ids) + 1)
    ag, ap = inter.sum(1, keepdims=True), inter.sum(0, keepdims=True)
    iou = (inter / np.maximum(ag + ap - inter, 1))[1:, 1:]
    r, c = linear_sum_assignment(-iou)
    out = []
    for t in THR:
        tp = int((iou[r, c] >= t).sum()); out.append((tp, len(p_ids) - tp, len(g_ids) - tp))
    return out

def split_touching(mask, min_dist):
    dist = ndi.distance_transform_edt(mask)
    peaks = feature.peak_local_max(dist, min_distance=min_dist, labels=measure.label(mask), exclude_border=False)
    markers = np.zeros(mask.shape, np.int32); markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    return segmentation.watershed(-dist, markers, mask=mask)

def score(name, files, gts, preds, rows):
    for f, gt, pr in zip(files, gts, preds):
        n_gt = len(np.unique(gt)) - 1
        for t, (tp, fp, fn) in zip(THR, match_counts(gt, pr)):
            rows.append(row("sphere", name, os.path.basename(f)[:-8], t, tp, fp, fn, n_gt))
    tifdir = out("predictions", "sphere", name, "x")[:-2]; os.makedirs(tifdir, exist_ok=True)
    for f, pr in zip(files, preds):
        tifffile.imwrite(os.path.join(tifdir, os.path.basename(f).replace("_img", "_pred")), pr.astype(np.uint16))

tr_f, tr_x, tr_y = load("train")
te_f, te_x, te_y = load("test")
areas = np.concatenate([[r.area for r in measure.regionprops(y)] for y in tr_y])
min_area = int(np.percentile(areas, 2))                      # from training annotations
min_dist = max(3, int(np.sqrt(np.percentile(areas, 25) / np.pi)))  # ~ radius of a small sphere
print("train objects", len(areas), "min_area", min_area, "min_dist", min_dist, flush=True)

def postprocess(fg, erode_r, min_a):
    """Shared post-processing: undo halo dilation (erosion), drop small debris, split touching spheres,
    then grow labels back by the eroded radius."""
    m = morphology.binary_erosion(fg, morphology.disk(erode_r)) if erode_r else fg
    m = morphology.remove_small_objects(m, min_a)
    lab = split_touching(m, min_dist) if m.any() else np.zeros(m.shape, np.int32)
    return segmentation.expand_labels(lab, erode_r // 2) if erode_r else lab

def tune_post(fg_list, ys):
    """Grid over erosion radius and minimum area on TRAINING images only (mean F1 at IoU 0.5)."""
    best, best_f1 = None, -1
    for r in (0, 1, 2, 3, 4):
        for q in (2, 10, 25, 40):
            a = int(np.percentile(areas, q)); f1s = []
            for fg, y in zip(fg_list, ys):
                tp, fp, fn = match_counts(y, postprocess(fg, r, a))[0]; f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
            if np.mean(f1s) > best_f1: best, best_f1 = (r, a), np.mean(f1s)
    return best, best_f1

# ---------- 1. threshold on texture -------------------------------------------------------------
def threshold_seg(im, win, open_r):
    x = filters.gaussian(norm(im), 1)
    mean = ndi.uniform_filter(x, win); sq = ndi.uniform_filter(x * x, win)
    tex = np.sqrt(np.clip(sq - mean ** 2, 0, None))
    m = tex > filters.threshold_otsu(tex)
    m = ndi.binary_fill_holes(morphology.binary_opening(m, morphology.disk(open_r)))
    m = morphology.remove_small_objects(m, min_area)
    return split_touching(m, min_dist)

best, best_f1 = None, -1
for win in (5, 9, 15):                                       # parameter choice on TRAIN images only
    for open_r in (1, 2, 4):
        f1s = []
        for x, y in zip(tr_x[::4], tr_y[::4]):
            tp, fp, fn = match_counts(y, threshold_seg(x, win, open_r))[0]
            f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
        if np.mean(f1s) > best_f1: best, best_f1 = (win, open_r), np.mean(f1s)
print("threshold params (train-selected)", best, "train F1@0.5 %.3f" % best_f1, flush=True)
def texture_fg(im, win, open_r):
    x = filters.gaussian(norm(im), 1)
    mean = ndi.uniform_filter(x, win); sq = ndi.uniform_filter(x * x, win)
    tex = np.sqrt(np.clip(sq - mean ** 2, 0, None))
    return ndi.binary_fill_holes(morphology.binary_opening(tex > filters.threshold_otsu(tex), morphology.disk(open_r)))
post_t, f1_t = tune_post([texture_fg(x, *best) for x in tr_x[::2]], tr_y[::2])
print("threshold post-processing (train-selected erode_r, min_area)", post_t, "train F1@0.5 %.3f" % f1_t, flush=True)
rows = []
score("threshold", te_f, te_y, [postprocess(texture_fg(x, *best), *post_t) for x in te_x], rows)
write_rows(out("results", "sphere__threshold.csv"), rows)

# ---------- 2. ilastik-style pixel classifier -----------------------------------------------------
SIGMAS = (0.7, 1.0, 1.6, 3.5, 5.0, 10.0)
def features(im):
    x = norm(im); fs = [x]
    for s in SIGMAS:
        g = filters.gaussian(x, s); fs += [g, ndi.gaussian_laplace(x, s), ndi.gaussian_gradient_magnitude(x, s)]
        if s >= 1.0:
            fs += list(feature.structure_tensor_eigenvalues(feature.structure_tensor(x, sigma=s, order="rc")))
            fs += list(feature.hessian_matrix_eigvals(feature.hessian_matrix(x, sigma=s, order="rc", use_gaussian_derivatives=False)))
    return np.stack(fs, -1).astype(np.float32)

def classes(y):
    fg = y > 0
    boundary = segmentation.find_boundaries(y, mode="inner") | (morphology.binary_dilation(fg, morphology.disk(2)) & ~fg)
    c = np.zeros(y.shape, np.uint8); c[fg] = 1; c[boundary] = 2   # 0 bg, 1 interior, 2 boundary
    return c

X, Y = [], []
for x, y in zip(tr_x, tr_y):
    F, C = features(x), classes(y)
    for k, n in ((0, 3000), (1, 2000), (2, 2000)):              # class-balanced pixel sampling
        idx = np.flatnonzero(C.ravel() == k)
        if len(idx): pick = rng.choice(idx, min(n, len(idx)), replace=False); X.append(F.reshape(-1, F.shape[-1])[pick]); Y.append(np.full(len(pick), k))
X, Y = np.concatenate(X), np.concatenate(Y)
print("pixel classifier training pixels", X.shape, np.bincount(Y), flush=True)
rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=0, min_samples_leaf=5).fit(X, Y)

def pixclass_seg(im):
    F = features(im); P = rf.predict_proba(F.reshape(-1, F.shape[-1])).reshape(*im.shape, 3)
    fg = morphology.remove_small_objects(ndi.binary_fill_holes((P[..., 1] + P[..., 2]) > 0.5), min_area)
    seeds = measure.label(morphology.binary_opening(P[..., 1] > 0.5, morphology.disk(1)) & fg)
    lab = segmentation.watershed(P[..., 2], seeds, mask=fg)
    return morphology.remove_small_objects(lab, min_area)

def pixclass_fg(im):
    F = features(im); P = rf.predict_proba(F.reshape(-1, F.shape[-1])).reshape(*im.shape, 3)
    return ndi.binary_fill_holes(P[..., 1] > 0.5)               # sphere-interior probability
# post-processing tuned on training images (optimistic: the forest has seen pixels of these images)
post_p, f1_p = tune_post([pixclass_fg(x) for x in tr_x[::2]], tr_y[::2])
print("pixel classifier post-processing (train-selected)", post_p, "train F1@0.5 %.3f" % f1_p, flush=True)
rows = []
score("pixel_classifier", te_f, te_y, [postprocess(pixclass_fg(x), *post_p) for x in te_x], rows)
write_rows(out("results", "sphere__pixel_classifier.csv"), rows)
