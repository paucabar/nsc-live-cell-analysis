"""Convert the Incucyte seeding-density movies (whole-well 4x phase contrast, one well per density) into
grayscale TIFF stacks for segmentation and tracking.

Input (read only): <repo>/UncuCyte Videos/VID9_<density>_<well>_1.mp4 for the four-density series
  (2.5, 5, 10, 20 cells/uL; 0.5K, 1K, 2K, 4K cells per well).
Processing: frames are gray (R = G = B except for the overlays), so channel 0 is kept as 8-bit; the bottom
  band carrying the scale bar and the time stamp is cropped away (rows from the first overlay row down).
Time: one frame every 3 h from 0 h (time stamps read from the montages: 0d 0h 0m, 0d 2h 58m, ...);
  the last frame of each movie is a duplicate and is dropped -> 47 frames, 0-138 h.
Pixel size: from the Incucyte overlay "4,72 x 4,07 mm" for an 834 x 720 frame -> 4720/834 = 5.66 um/px.
Output: neurospheres_density/data/<density>_<well>.tif (T, Y, X uint8) and
  neurospheres_density/data/stamps/<density>_<well>_stamps.png (montage of the time stamps of all frames, to
  read the acquisition times by eye) and data/conversion.csv (frames, crop, pixel size).

Run in the cpsam env:  python -I 01_convert_videos.py
"""
import csv
import glob
import os
import sys
import re

import cv2
import numpy as np
import tifffile

# Provenance only: how the deposited stacks (data record: neurospheres/density/stacks/) were made from the Incucyte
# MP4 video exports, which are not deposited.  usage: python -I convert_videos.py <folder with the MP4 files>
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir
from common import OUT as _OUT

SRC = sys.argv[1]
OUT = str(_OUT / "stacks")
FIELD_MM = 4.72  # width of the field in mm, from the overlay
os.makedirs(os.path.join(OUT, "stamps"), exist_ok=True)


def read_frames(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    return np.stack(frames)


rows = []
for f in sorted(glob.glob(os.path.join(SRC, "VID9_*_*_1.mp4"))):
    m = re.match(r"VID9_([0-9.]+)_([A-H]\d+)_1\.mp4", os.path.basename(f))
    if not m or m.group(2) not in ("G8", "F9", "F10", "F11"):  # density series only (E-row = other experiment)
        continue
    dens, well = float(m.group(1)), m.group(2)
    a = read_frames(f)  # T, Y, X, 3 (BGR)
    # the export repeats the last frame (same time stamp, mean |diff| < 0.1 grey level) -> drop it
    if np.abs(a[-1].astype(int) - a[-2]).mean() < 0.5:
        a = a[:-1]
    t, h, w, _ = a.shape
    # overlay pixels: coloured (yellow scale bar) or the black time-stamp box (near 0 in every frame)
    chroma = (a.max(-1).astype(int) - a.min(-1)).max(0) > 30
    black = a.max(-1).max(0) < 15
    ov_rows = np.where((chroma | black).any(1))[0]
    ov_rows = ov_rows[ov_rows > h // 2]  # overlays are in the bottom half
    y_cut = int(ov_rows.min()) - 4  # small margin above the first overlay row
    stack = a[:, :y_cut, :, 0].copy()
    name = f"{dens:g}_{well}"
    tifffile.imwrite(os.path.join(OUT, f"{name}.tif"), stack, imagej=True,
                     resolution=(1 / (FIELD_MM * 1000 / w), 1 / (FIELD_MM * 1000 / w)),
                     metadata={"axes": "TYX", "unit": "um"})
    # time-stamp montage: bottom-right corner of each frame, 6 per row
    crops = [a[i, h - 34:h, w - 170:w] for i in range(t)]
    crops += [np.zeros_like(crops[0])] * (-len(crops) % 6)
    mont = np.vstack([np.hstack(crops[i:i + 6]) for i in range(0, len(crops), 6)])
    cv2.imwrite(os.path.join(OUT, "stamps", f"{name}_stamps.png"), mont)
    rows.append({"file": os.path.basename(f), "name": name, "cells_per_uL": dens, "frames": t, "interval_h": 3,
                 "width": w, "height_kept": y_cut, "height_orig": h, "pixel_um": round(FIELD_MM * 1000 / w, 3)})
    print(rows[-1], flush=True)

with open(os.path.join(OUT, "conversion.csv"), "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
    wr.writeheader()
    wr.writerows(rows)
