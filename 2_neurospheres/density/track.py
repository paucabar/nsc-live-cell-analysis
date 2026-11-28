"""TrackMate on the density label movies (Fiji, headless): neurosphere linking and fusion (track merging).

Runs 2_neurospheres/fiji/trackmate_labels_merging.py once per movie. Spots: label-image detector,
objects >= 30 um (AREA >= 707 um^2) kept before linking; LAP tracker with merging, gap closing over 1 frame, no
splitting. Writes <output_root>/neurospheres/density/tracking/<run>_spots.csv and _edges.csv.

  python -I track.py      # link = merge = 180 um (the chapter setting), all four movies

Needs [tools] fiji in config.ini (Fiji with TrackMate; the chapter used TrackMate 8.1.6).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script dir
from common import CFG, FIJI_SCRIPTS, LINK, NAMES, OUT, labels_dir

MIN_AREA_UM2 = 707.0   # equivalent diameter 30 um


def runs() -> list[dict]:
    """One run per movie: link = merge distance (merge 0 = same as link), default LAP cost settings."""
    return [dict(movie=m, link=LINK, name=f"{m}_d{LINK}") for m in NAMES]


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    if not CFG.fiji:
        sys.exit("Set [tools] fiji in config.ini")
    script = FIJI_SCRIPTS / "trackmate_labels_merging.py"
    labels = labels_dir()
    print(f"labels from {labels}")
    for r in runs():
        prefix = OUT / "tracking" / r["name"]
        prefix.parent.mkdir(parents=True, exist_ok=True)
        args = (f"label_path='{(labels / (r['movie'] + '_labels.tif')).as_posix()}',out_prefix='{prefix.as_posix()}',"
                f"max_dist={float(r['link'])},min_area_um2={MIN_AREA_UM2},area_penalty={float(r.get('area_penalty', 0))},"
                f"merge_dist={float(r.get('merge', 0))},cutoff_percentile={r.get('cutoff', 0.9)},"
                f"alt_cost_factor={r.get('alt', 1.05)}")
        log = prefix.parent / (prefix.name + ".log")   # not with_suffix: names like 2.5_G8 contain dots
        start = time.time() - 1
        with open(log, "w", encoding="utf-8") as fh:
            p = subprocess.run([CFG.fiji, "--headless", "--console", "--run", str(script), args],
                               stdout=fh, stderr=subprocess.STDOUT)
        # Success is judged from the output tables: recent Fiji launchers do not always pass the script's console
        # output through, so the log can stay empty even when TrackMate ran.
        spots, edges = Path(str(prefix) + "_spots.csv"), Path(str(prefix) + "_edges.csv")
        if p.returncode != 0 or not spots.exists() or not edges.exists() or spots.stat().st_mtime < start:
            sys.exit(f"TrackMate failed for {r['name']} (log: {log})")
        n_spots = sum(1 for _ in open(spots)) - 1
        n_links = sum(1 for _ in open(edges)) - 1
        print(f"{r['name']}: {n_spots} spots, {n_links} links")


if __name__ == "__main__":
    main()
