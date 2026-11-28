"""Demonstration of the QuPath route of Subheading 2.3 on the density movies, headless (the chapter's density
results come from the Python segmentation, density/segment_movies.py): project -> Cellpose-SAM detection on every
time point (qupath-daily detection_extensions/cpsam_detection_multidimensional.groovy, BIOP Cellpose extension) ->
detection measurement tables -> per-frame counts compared with the Python segmentation (segment_movies.py).

Steps (all outputs below <output_root>/neurospheres/qupath/):
  1. a QuPath project with the four density stacks (5.66 um/px, as deposited)
  2. a configured copy of the qupath-daily detection script: final neurosphere model, detection at 2.48 um/px
     (the pixel size the model was trained at; the extension rescales the images), channel 0, class
     "Neurosphere", plus an export of the detection measurements of each image (measurements/<image>.tsv)
  3. compare_counts(): objects >= 150 um^2 and >= 50 um per frame, QuPath vs the Python labels

Requires QuPath 0.7 with the BIOP Cellpose extension 0.12.1 (tested), and in config.ini [tools]: qupath (console
executable), qupath_daily (a copy of qupath-daily v1.0.0, DOI 10.5281/zenodo.24628553) and cellpose_python (the
Python of the environment with Cellpose 4; headless QuPath does not read the extension's GUI preference).

usage:  python -I run_qupath_pipeline.py [--compare-only]
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "density"))  # density/common.py
from common import CFG, MODEL, NAMES, labels_dir, stacks_dir

OUT = CFG.output("neurospheres", "qupath")
PX_MODEL = 2.48
MIN_AREA_UM2 = 150.0


def groovy_str(p: Path | str) -> str:
    return str(p).replace("\\", "/")


def write_scripts() -> tuple[Path, Path]:
    create = OUT / "create_project.groovy"
    create.write_text(f"""// Create the QuPath project with the density stacks (written by run_qupath_pipeline.py)
import qupath.lib.projects.Projects
import qupath.lib.images.servers.ImageServerProvider
import java.awt.image.BufferedImage
def dir = new File('{groovy_str(OUT / 'project')}')
dir.mkdirs()
def project = Projects.createProject(dir, BufferedImage.class)
{[groovy_str(stacks_dir() / (n + '.tif')) for n in NAMES]}.each {{ path ->
    def support = ImageServerProvider.getPreferredUriImageSupport(BufferedImage.class, path)
    def entry = project.addImage(support.getBuilders().get(0))
    entry.setImageName(new File(path).getName())
    def imageData = entry.readImageData()
    entry.saveImageData(imageData)
}}
project.syncChanges()
println "Project created with ${{project.getImageList().size()}} images"
""", encoding="utf-8")

    src = Path(CFG.qupath_daily) / "detection_extensions" / "cpsam_detection_multidimensional.groovy"
    if not src.exists():
        sys.exit(f"qupath-daily detection script not found: {src} (set [tools] qupath_daily in config.ini)")
    t = src.read_text(encoding="utf-8")
    subs = [("def pathModel = 'cpsam'", f"def pathModel = '{groovy_str(MODEL)}'"),
            (".pixelSize( 1 )", f".pixelSize( {PX_MODEL} )"),
            (".channels( 0,1 )", ".channels( 0 )"),
            ('.classify("YOUR_CLASS_NAME")', '.classify("Neurosphere")')]
    for old, new in subs:
        if t.count(old) != 1:
            sys.exit(f"unexpected qupath-daily script version: '{old}' not found once in {src}")
        t = t.replace(old, new)
    py = groovy_str(CFG.cellpose_python)
    header = ("// Configured copy of qupath-daily cpsam_detection_multidimensional.groovy (run_qupath_pipeline.py)\n"
              "// Headless QuPath does not load the extension's Python path preference, so it is set here\n"
              "def setup = qupath.ext.biop.cellpose.CellposeSetup.getInstance()\n"
              f"setup.setCellposePythonPath('{py}')\nsetup.setCellposeSAMPythonPath('{py}')\n\n")
    footer = ("\n// Detection measurements of this image (one row per detection; Timepoint = frame index)\n"
              f"def measDir = new File('{groovy_str(OUT / 'measurements')}')\nmeasDir.mkdirs()\n"
              "saveDetectionMeasurements(new File(measDir, getProjectEntry().getImageName().replace('.tif', '') + '.tsv').getPath())\n")
    detect = OUT / "detect_neurospheres.groovy"
    detect.write_text(header + t + footer, encoding="utf-8")
    return create, detect


def run_qupath(create: Path, detect: Path) -> None:
    if not CFG.qupath or not CFG.cellpose_python:
        sys.exit("Set [tools] qupath and cellpose_python in config.ini")
    qpproj = OUT / "project" / "project.qpproj"
    if not qpproj.exists():
        subprocess.run([CFG.qupath, "script", str(create)], check=True)
    # -s saves the detections in the project, so they can be inspected in the QuPath GUI afterwards
    subprocess.run([CFG.qupath, "script", "-p", str(qpproj), "-s", str(detect)], check=True)


def compare_counts() -> None:
    import numpy as np
    import tifffile
    rows = []
    for name in NAMES:
        tsv = OUT / "measurements" / f"{name}.tsv"
        if not tsv.exists():
            sys.exit(f"missing {tsv}: run the QuPath step first")
        with open(tsv, encoding="utf-8") as fh:
            det = list(csv.DictReader(fh, delimiter="\t"))
        area_col = next(c for c in det[0] if c.startswith("Area") and ("µm" in c or "um" in c))
        t_col = next((c for c in det[0] if c.lower() in ("timepoint", "time", "t")), None)
        lab = tifffile.imread(labels_dir() / f"{name}_labels.tif").squeeze()
        for f in range(lab.shape[0]):
            a = np.array([float(r[area_col]) for r in det if t_col is None or int(float(r[t_col])) == f])
            a = a[a >= MIN_AREA_UM2]
            p = np.bincount(lab[f].ravel())[1:] * PX_MODEL ** 2
            p = p[p >= MIN_AREA_UM2]
            d_q, d_p = 2 * np.sqrt(a / np.pi), 2 * np.sqrt(p / np.pi)
            rows.append({"movie": name, "frame": f, "qupath_n": len(a), "python_n": len(p),
                         "qupath_n_ge50": int((d_q >= 50).sum()), "python_n_ge50": int((d_p >= 50).sum())})
    path = OUT / "qupath_vs_python_counts.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"-> {path}")
    for name in NAMES:
        r = [x for x in rows if x["movie"] == name]
        tq, tp = sum(x["qupath_n_ge50"] for x in r), sum(x["python_n_ge50"] for x in r)
        print(f"{name}: objects >= 50 um summed over frames QuPath {tq} vs Python {tp}; "
              f"all objects >= 150 um^2 QuPath {sum(x['qupath_n'] for x in r)} vs Python {sum(x['python_n'] for x in r)}")
    print("Note: the Python labels exclude objects touching the image border; QuPath keeps them, so QuPath counts\n"
          "are expected to be slightly higher (see also the tile-size note in qupath-daily's README).")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compare-only", action="store_true")
    a = ap.parse_args()
    if not a.compare_only:
        create, detect = write_scripts()
        run_qupath(create, detect)
    compare_counts()


if __name__ == "__main__":
    main()
