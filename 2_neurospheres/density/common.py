"""Paths shared by the density-movie scripts.

Inputs come from the data record (neurospheres/density/); every script writes below
<output_root>/neurospheres/density/. Steps that read labels or TrackMate tables use the ones produced in
<output_root> when they exist, otherwise the copies deposited in the data record, so each step can be run on
its own.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root (nslc)
from nslc.config import load_config

CFG = load_config()
DATA = CFG.data / "neurospheres" / "density"
OUT = CFG.output("neurospheres", "density")
FIJI_SCRIPTS = Path(__file__).resolve().parents[1] / "fiji"
MODEL = CFG.models / "benchmark" / "bench_sphere_dens_all"   # final neurosphere model (2.48 um/px)

# movie name = <cells per uL>_<well>; one well per seeding density, whole-well 4x phase contrast, every 3 h
MOVIES = [("2.5_G8", 2.5), ("5_F9", 5.0), ("10_F10", 10.0), ("20_F11", 20.0)]
NAMES = [m for m, _ in MOVIES]
LINK = 180  # chapter setting: TrackMate linking = merging distance (um)


def stacks_dir() -> Path:
    """Phase time-lapses (5.66 um/px), as deposited."""
    return DATA / "stacks"


def labels_dir() -> Path:
    """Label time-lapses (2.48 um/px): from segment_movies.py if run, else the deposited ones."""
    own = OUT / "labels"
    return own if any(own.glob("*_labels.tif")) else DATA / "labels"


def tracking_dir() -> Path:
    """TrackMate spot/edge tables: from track.py if run, else the deposited ones."""
    own = OUT / "tracking"
    return own if any(own.glob("*_edges.csv")) else DATA / "tracking"
