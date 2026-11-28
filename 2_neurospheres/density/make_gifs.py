"""Tracking QC videos of the density movies (the videos of Subheading 2.4 in the data record).

Runs 2_neurospheres/fiji/trackmate_merge_gif.py in Fiji (with a display: TrackMate's overlay capture needs one),
which re-runs TrackMate with the chapter setting and writes RGB overlay movies on the native phase stacks, then
converts them to animated GIFs with rgb_to_gif.py.

  python -I make_gifs.py [link=180]
-> <output_root>/neurospheres/density/gifs/<movie>_d<link>.gif   (RGB TIFFs in gifs/rgb/)

Needs [tools] fiji in config.ini. Fiji opens windows while it runs and closes itself at the end.
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script dir
from common import CFG, FIJI_SCRIPTS, LINK, NAMES, OUT, labels_dir, stacks_dir

link = int(sys.argv[1]) if len(sys.argv) > 1 else LINK
if not CFG.fiji:
    sys.exit("Set [tools] fiji in config.ini")
rgb = OUT / "gifs" / "rgb"
rgb.mkdir(parents=True, exist_ok=True)
# Every #@ parameter must be given: a missing one opens an input dialog instead of using the default
args = (f"labels_dir='{labels_dir().as_posix()}',raw_dir='{stacks_dir().as_posix()}',out_dir='{rgb.as_posix()}',"
        f"movies='{','.join(NAMES)}',dists='{link}',min_area_um2=707.0,raw_pixel_um=5.659,tail_frames=8,"
        f"max_merges=5,merge_dist=0.0")
subprocess.run([CFG.fiji, "--run", str(FIJI_SCRIPTS / "trackmate_merge_gif.py"), args], check=True)
subprocess.run([sys.executable, "-I", str(Path(__file__).resolve().parent / "rgb_to_gif.py"), str(rgb),
                str(OUT / "gifs")], check=True)
