# CellProfiler pipeline — adherent NSCs, dataset A (experiment 20251124)

`nsc_morphology_phase_20251124.cppipe` (CellProfiler 4.2.8, RunCellpose plugin) measures the morphology of adherent
neural stem cells imaged on an Incucyte S3 (20x phase contrast), Control vs BMP4, from seeding (0 h) to 48 h.
Cells were seeded in Control or BMP4 medium immediately before imaging started. The chapter analyses the hourly
time points (49 × 108 fields = 5,292 image sets; Section 3).

Cells are segmented from phase contrast with the fine-tuned Cellpose-SAM model
`cpsam_nsc-bend_incucyte_phase_20x_v0_1` (data record: `models/adherent_cpsam/`), run by RunCellpose in the Docker
image `cellpose-custom:4.0.6-cu128` on the GPU (see `docker/SETUP_CELLPROFILER.md`).

## Files

| File | |
|---|---|
| `nsc_morphology_phase_20251124.cppipe` | the pipeline used for the chapter; the model folder is the placeholder `MODEL_FOLDER` |
| `run_cellprofiler.py` | writes the file lists and a copy of the pipeline with the model folder from `config.ini`, and runs CellProfiler headless |
| `build_pipeline_phase.py` | how the pipeline was built from the original lab pipeline (`original_lab_pipeline.cppipe`); rebuilding gives the same file |

```
python -I run_cellprofiler.py --test      # 3 image sets (B3, B5, C5; field 1; 0 h)
python -I run_cellprofiler.py             # 5,292 hourly image sets in 4 batches (as in the chapter)
```

Outputs go to `<output_root>/adherent/cellprofiler/hourly/batch<k>/` (`measurements/`, `cell_masks/`, `overlays/`).
The batches contain the same image sets, in the same order, as in the chapter's run, so the tables match the ones in
the data record (`adherent/20251124/cellprofiler/hourly/batch<k>/measurements/`). The analysis
(`3_adherent/analysis/`) starts from those tables, so the CellProfiler step can be skipped.

## Experiment

| | |
|---|---|
| Plate | VID10161, plate map `adherent/20251124/plate_map.csv` (data record) |
| Layout | rows B–D = animals S1–S3; columns 3–4 Control, 5–6 BMP4; 9 fields per well (12 wells) |
| Time points | acquired every 30 min, 0–48 h; the chapter uses every hour (`00d00h00m` … `02d00h00m`) |
| Phase | `adherent/20251124/Raw/Phase/VID10161_Phase_<well>_<field>_<time>.tif` (uint8) |
| Pixel size | 0.62 µm/pixel (nominal Incucyte S3 20x; not stored in the TIFFs) |

Condition and animal are not in the file name; the analysis joins the plate map on `Metadata_Well`.

## Modules

| # | Module | What it does |
|---|---|---|
| 1 | Images | "Images only" filter; files come from `--file-list` (the module note mentions the 6-hourly subset of a first run; the file list decides which time points are processed) |
| 2 | Metadata | file-name regex (PlateID, Channel, Well, FOV, Day, Hour, Minute) |
| 3 | NamesAndTypes | all images → **PC** |
| 4 | Groups | none |
| 5 | MeasureImageQuality | image QC: blur metrics of PC (FocusScore; LocalFocusScore and Correlation at 20 px; PowerLogLogSlope) |
| 6 | RunCellpose | PC → **CellposeObjects** (cells); v4, custom model, GPU, flow 0.4, cellprob 0.0, min size 15, edge objects removed |
| 7 | ExpandOrShrinkObjects | skeletonize cells → SkeletonObjects |
| 8 | MeasureObjectSizeShape | CellposeObjects, Zernike + advanced |
| 9 | ConvertObjectsToImage | SkeletonObjects → SkeletonImage |
| 10–11 | ExpandOrShrinkObjects | cells → single point → 4 px disc = SeedObjects |
| 12 | MeasureObjectSkeleton | skeleton features of each cell, stored on SeedObjects |
| 13 | MeasureTexture | PC texture in cells, 256 grey levels, scales 1/3/5 |
| 14 | ConvertObjectsToImage | CellposeObjects → CellLabels (uint16) |
| 15 | SaveImages | `cell_masks/<PC name>_cells.tiff`, 16-bit label image |
| 16 | OverlayOutlines | PC with cell outlines (yellow) |
| 17 | DisplayDataOnImage | cell numbers (cyan) on the overlay |
| 18 | SaveImages | `overlays/<PC name>_overlay.png` |
| 19 | ExportToSpreadsheet | `measurements/NSC_20251124_{Image,Experiment,CellposeObjects,SeedObjects}.csv` |

Skeleton features (`ObjectSkeleton_*`) are in `NSC_20251124_SeedObjects.csv`; SeedObjects are numbered like the
cells, so join on `ImageNumber` + `ObjectNumber`.

## Differences from the original lab pipeline (`original_lab_pipeline.cppipe`)

- Images: the `file does contain "03d00h00m"` filter is removed; the time points come from the file list.
- New: MeasureImageQuality (module 5) and cell label-mask export (modules 14–15). QC is measured in the pipeline but
  decided in the analysis (`3_adherent/analysis/step1_load_qc.py`): an image set is excluded if its
  `ImageQuality_LocalFocusScore_PC_20` is far below that of the other images of the same time point (robust z of the
  log score < −3.5), and cells are flagged by the dead-cell rule. Nothing is removed in the pipeline, so thresholds
  stay visible and can be changed without re-running segmentation.
- Overlay: cell outlines yellow (were green), cell numbers cyan (were red).
- Output paths are relative to the default output folder (`-o`) instead of fixed folders; ExportToSpreadsheet
  exports selected tables with the prefix `NSC_20251124_` and overwrites existing files.
- Unchanged: RunCellpose (model and all settings), skeleton modules, MeasureObjectSizeShape, MeasureTexture.

## Notes

- On Windows, CellProfiler 4.2.8 fails at start-up when the working directory is on a different drive than the
  user's home (`ValueError: path is on mount 'C:', start on mount 'D:'`); `run_cellprofiler.py` starts it from the
  temporary folder.
- Start-up messages about missing optional plugin dependencies (`jpype`, `cellpose_omni`, `stardist`) are harmless.
- On the reference machine (RTX 5070), one CellProfiler process took about 14 s per image set, mostly Docker start-up;
  four processes in parallel (`--batch 1` … `--batch 4` in separate terminals) brought this to about 5 s per set.
