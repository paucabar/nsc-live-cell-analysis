"""Assemble nsc_morphology_phase_20251124.cppipe from the original lab phase-only profiling pipeline
(original_lab_pipeline.cppipe), adapted to the 20251124 time course (file list, relative output folders,
cell label masks, image-quality metrics). No nuclear channel. The model folder stays a placeholder
(MODEL_FOLDER), filled in by run_cellprofiler.py.

usage: python -I build_pipeline_phase.py original_lab_pipeline.cppipe nsc_morphology_phase_20251124.cppipe [--quality-only]

--quality-only writes a short pipeline (input modules + MeasureImageQuality + export of the Image table)
for checking image quality without segmentation.
"""
import re
import sys

src, dst = sys.argv[1], sys.argv[2]
quality_only = "--quality-only" in sys.argv[3:]
txt = open(src, encoding="utf-8").read()
header, body = txt.split("\n\n", 1)
mods = {}
for b in body.strip("\n").split("\n\n"):
    mods[int(re.search(r"module_num:(\d+)", b).group(1))] = b

HDR = ("{name}:[module_num:0|svn_version:'Unknown'|variable_revision_number:{rev}|show_window:False|"
       "notes:[{notes}]|batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False]")


def new(name, rev, settings, notes=""):
    n = "'" + notes.replace("'", "") + "'" if notes else ""
    return HDR.format(name=name, rev=rev, notes=n) + "\n" + "\n".join("    " + s for s in settings)


images = new("Images", 2, [":", "Filter images?:Images only",
    r'Select the rule criteria:and (extension does isimage) (directory doesnot containregexp "[\\\\/]\\.")'],
    "Files are supplied with --file-list (file_list_phase_20251124.txt): Phase TIFFs for 9 time points (0-48 h, every 6 h).")

# Only phase images are in the file list, so the original "All images -> PC" assignment is kept (mods[3]).

quality = new("MeasureImageQuality", 6, ["Calculate metrics for which images?:Select...", "Image count:1",
    "Scale count:1", "Threshold count:0", "Select the images to measure:PC", "Include the image rescaling value?:No",
    "Calculate blur metrics?:Yes", "Spatial scale for blur measurements:20", "Calculate saturation metrics?:No",
    "Calculate intensity metrics?:No", "Calculate thresholds?:No", "Use all thresholding methods?:No"],
    "Image-quality control: blur metrics of the phase image (FocusScore, LocalFocusScore and Correlation at a "
    "20-pixel scale, PowerLogLogSlope). Out-of-focus images are flagged in the analysis, not removed here.")

labels = new("ConvertObjectsToImage", 1, ["Select the input objects:CellposeObjects", "Name the output image:CellLabels",
    "Select the color format:uint16", "Select the colormap:Default"])


def save(image, prefix, suffix, fmt, folder, depth):
    return new("SaveImages", 16, ["Select the type of image to save:Image", "Select the image to save:" + image,
        "Select method for constructing file names:From image filename", "Select image name for file prefix:" + prefix,
        "Enter single file name:OrigBlue", "Number of digits:4", "Append a suffix to the image file name?:Yes",
        "Text to append to the image name:" + suffix, "Saved file format:" + fmt,
        "Output file location:Default Output Folder sub-folder|" + folder, "Image bit depth:" + depth,
        "Overwrite existing files without warning?:Yes", "When to save:Every cycle",
        "Record the file and path information to the saved image?:No", "Create subfolders in the output folder?:No",
        "Base image folder:Elsewhere...|", "How to save the series:T (Time)", "Save with lossless compression?:Yes"])


save_labels = save("CellLabels", "PC", "_cells", "tiff", "cell_masks", "16-bit integer")
overlay = mods[13].replace("Select outline color:green", "Select outline color:yellow")
display = mods[14].replace("Text color:red", "Text color:cyan")
save_overlay = save("DisplayImage", "PC", "_overlay", "png", "overlays", "8-bit integer")


def grp(what, fname):
    return ["Data to export:" + what, "Combine these object measurements with those of the previous object?:No",
            "File name:" + fname, "Use the object name for the file name?:Yes"]


export = new("ExportToSpreadsheet", 13, ['Select the column delimiter:Comma (",")',
    "Add image metadata columns to your object data file?:Yes", "Add image file and folder names to your object data file?:Yes",
    "Select the measurements to export:No", "Calculate the per-image mean values for object measurements?:No",
    "Calculate the per-image median values for object measurements?:No",
    "Calculate the per-image standard deviation values for object measurements?:No",
    "Output file location:Default Output Folder sub-folder|measurements", "Create a GenePattern GCT file?:No",
    "Select source of sample row name:Metadata", "Select the image to use as the identifier:None",
    "Select the metadata to use as the identifier:None", "Export all measurement types?:No",
    "Press button to select measurements:", "Representation of Nan/Inf:NaN", "Add a prefix to file names?:Yes",
    "Filename prefix:NSC_20251124_", "Overwrite existing files without warning?:Yes"]
    + grp("Image", "Image.csv") + grp("Experiment", "Experiment.csv") + grp("CellposeObjects", "CellposeObjects.csv")
    + grp("SeedObjects", "SeedObjects.csv"),
    "Exports Image (incl. Count_*), Experiment, cells (CellposeObjects) and SeedObjects "
    "(skeleton features, same numbering as cells).")

# mods: 2 Metadata, 3 NamesAndTypes, 4 Groups, 5 RunCellpose, 6 skeletonize, 7 MeasureObjectSizeShape (cells),
# 8 ConvertObjectsToImage (skeleton), 9-10 seed objects, 11 MeasureObjectSkeleton, 12 MeasureTexture
seq = [images, mods[2], mods[3], mods[4], quality, mods[5], mods[6], mods[7], mods[8], mods[9], mods[10], mods[11],
       mods[12], labels, save_labels, overlay, display, save_overlay, export]
if quality_only:
    seq = [images, mods[2], mods[3], mods[4], quality,
           export.split("\n    Data to export:Experiment")[0].replace("Image, Experiment, cells (CellposeObjects) and SeedObjects "
           "(skeleton features, same numbering as cells)", "Image (image-quality measurements)")]
out = [re.sub(r"module_num:\d+", "module_num:%d" % i, b, count=1) for i, b in enumerate(seq, 1)]
header = re.sub(r"ModuleCount:\d+", "ModuleCount:%d" % len(seq), header)
open(dst, "w", encoding="utf-8", newline="\n").write(header + "\n\n" + "\n\n".join(out) + "\n")
print("modules", len(seq))
