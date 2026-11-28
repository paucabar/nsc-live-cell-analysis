"""Convert the RGB TrackMate overlay movies (2_neurospheres/fiji/trackmate_merge_gif.py, run by make_gifs.py) to animated GIFs.

Each frame gets its own 256-colour palette (median cut, no dithering), so the phase background keeps many grey
levels instead of the ~20 left by ImageJ's single 8-bit colour conversion of the whole stack.

Run in the analysis env:  python -I rgb_to_gif.py <rgb_dir> <gif_dir> [fps]
  <rgb_dir>/<name>_rgb.tif  ->  <gif_dir>/<name>.gif
"""
import glob
import os
import sys

import numpy as np
import tifffile
from PIL import Image

rgb_dir, gif_dir = sys.argv[1], sys.argv[2]
fps = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
for f in sorted(glob.glob(os.path.join(rgb_dir, "*_rgb.tif"))):
    stack = tifffile.imread(f)                      # (T, H, W, 3) uint8
    if stack.ndim == 4 and stack.shape[1] == 3:     # (T, 3, H, W) -> channels last
        stack = np.moveaxis(stack, 1, -1)
    frames = [Image.fromarray(fr).quantize(256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
              for fr in stack]
    out = os.path.join(gif_dir, os.path.basename(f).replace("_rgb.tif", ".gif"))
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0)
    print("%s  %d frames  %.1f MB" % (out, len(frames), os.path.getsize(out) / 1e6))
