"""Run the CellProfiler pipeline on the dataset A phase images (experiment 20251124), headless.

Writes, below <output_root>/adherent/cellprofiler/:
  file_list_batch<k>.txt                the image sets of each batch (absolute paths into the data record)
  nsc_morphology_phase_20251124.cppipe  the pipeline with MODEL_FOLDER set to <models_root>/adherent_cpsam
  hourly/batch<k>/                      CellProfiler output (measurements/, cell_masks/, overlays/)
and runs one CellProfiler process per batch, one after the other (start several by hand with --batch k to use
more of the GPU). The chapter used the hourly time points (0-48 h, 49 x 108 = 5,292 image sets) in 4 batches.

Requirements (see docker/SETUP_CELLPROFILER.md): CellProfiler 4.2.8 with the RunCellpose plugin, Docker running
with GPU support, and the Docker image cellpose-custom:4.0.6-cu128; config.ini [tools] cellprofiler and
cellprofiler_plugins.

usage:
  python -I run_cellprofiler.py --test          # 3 image sets (B3, B5, C5; field 1; 0 h), a few minutes
  python -I run_cellprofiler.py --dry-run       # write file lists and pipeline only
  python -I run_cellprofiler.py [--every-hours 1] [--batches 4] [--batch K]
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root (nslc)
from nslc.config import load_config

HERE = Path(__file__).resolve().parent
PIPELINE = HERE / "nsc_morphology_phase_20251124.cppipe"
# Incucyte file names: VID10161_Phase_<well>_<field>_<DD>d<HH>h<MM>m.tif
NAME = re.compile(r"VID10161_Phase_([A-H]\d+)_(\d+)_(\d{2})d(\d{2})h(\d{2})m\.tif$")


def image_sets(raw: Path, every_hours: int) -> list[Path]:
    """Phase images at whole hours divisible by every_hours, sorted by time point, then file name."""
    sets = []
    for p in raw.glob("VID10161_Phase_*.tif"):
        m = NAME.match(p.name)
        if not m or m.group(5) != "00":
            continue
        hours = int(m.group(3)) * 24 + int(m.group(4))
        if hours % every_hours == 0:
            sets.append((hours, p.name, p))
    return [p for _, _, p in sorted(sets)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--every-hours", type=int, default=1, help="time step in hours (chapter: 1)")
    ap.add_argument("--batches", type=int, default=4, help="number of batches (image sets assigned round-robin)")
    ap.add_argument("--batch", type=int, help="run only this batch (1-based)")
    ap.add_argument("--test", action="store_true", help="3 image sets only (B3, B5, C5; field 1; 0 h)")
    ap.add_argument("--dry-run", action="store_true", help="write file lists and pipeline, do not run CellProfiler")
    a = ap.parse_args()

    cfg = load_config()
    raw = cfg.data / "adherent" / "20251124" / "Raw" / "Phase"
    out = cfg.output("adherent", "cellprofiler")

    sets = image_sets(raw, a.every_hours)
    if a.test:
        keep = {"VID10161_Phase_%s_1_00d00h00m.tif" % w for w in ("B3", "B5", "C5")}
        sets, a.batches, a.batch = [p for p in sets if p.name in keep], 1, None
    if not sets:
        sys.exit(f"No phase images found in {raw}")
    print(f"{len(sets)} image sets ({'test' if a.test else f'every {a.every_hours} h'}), {a.batches} batch(es)")

    model_folder = cfg.models / "adherent_cpsam"
    pipe = PIPELINE.read_text(encoding="utf-8").replace("MODEL_FOLDER", str(model_folder).replace("\\", "\\\\"))
    pipe_path = out / PIPELINE.name
    pipe_path.write_text(pipe, encoding="utf-8", newline="\n")

    run_name = "test" if a.test else ("hourly" if a.every_hours == 1 else f"every{a.every_hours}h")
    lists = []
    for k in range(a.batches):
        lst = out / f"file_list_{run_name}_batch{k + 1}.txt"
        lst.write_text("\n".join(str(p) for p in sets[k::a.batches]) + "\n", encoding="utf-8")
        lists.append(lst)
    print(f"file lists and pipeline -> {out}")
    if a.dry_run:
        return
    if not cfg.cellprofiler or not cfg.cellprofiler_plugins:
        sys.exit("Set [tools] cellprofiler and cellprofiler_plugins in config.ini")

    for k, lst in enumerate(lists, 1):
        if a.batch and k != a.batch:
            continue
        res = out / run_name / f"batch{k}"
        res.mkdir(parents=True, exist_ok=True)
        cmd = [cfg.cellprofiler, "-c", "-r", "-p", str(pipe_path), "--plugins-directory", cfg.cellprofiler_plugins,
               "--file-list", str(lst), "-o", str(res)]
        print("running:", " ".join(cmd))
        # CellProfiler 4.2.8 on Windows fails at start-up when the working directory is on another drive than the
        # user's home ("path is on mount C:, start on mount D:"), so it is started from a temporary folder there.
        subprocess.run(cmd, cwd=tempfile.gettempdir() if os.name == "nt" else None, check=True)
        print(f"batch {k} done -> {res}")


if __name__ == "__main__":
    main()
