# nsc-live-cell-analysis

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24635439.svg)](https://doi.org/10.5281/zenodo.24635439)

Code for the chapter **"Bioimage Analysis for Live-Cell Imaging of Neural Stem Cell Cultures"**
(Carrillo-Barberà P, Sgattoni C, Porlan E, Morante-Redolat JM, Fariñas I; Neuromethods, Springer; in press).

The scripts reproduce the analyses of the chapter's three parts from the data deposited on Zenodo in two records:
the **annotated datasets** (DOI: [10.5281/zenodo.24634284](https://doi.org/10.5281/zenodo.24634284)) and the
**analysis data and trained models** (DOI: [10.5281/zenodo.24634780](https://doi.org/10.5281/zenodo.24634780)).

| Chapter | Case study | Folder |
|---|---|---|
| Subheadings 2.2, 4.3; Table 2; Figs. 2 and 4 | Segmentation benchmarks: neurospheres (Table 2) and adherent cells; fine-tuning on the density movies | `1_benchmarks/` |
| Section 2 (2.1–2.4); Fig. 3; videos | Floating neurospheres: seeding-density time-lapses, segmentation, the QuPath route, TrackMate fusion tracking, readouts | `2_neurospheres/` |
| Section 3; Figs. 4–6; Box 5 | Adherent NSCs: CellProfiler pipeline (Cellpose-SAM in Docker), image QC, time course, morphological profiling, replication | `3_adherent/` |

The annotated datasets, used to train and benchmark the segmentation models, are a resource on their own: manually
annotated phase-contrast images with instance label masks and their training/test splits, reusable under CC-BY 4.0:
neurospheres (96 images at 10x with 1,200 spheres, and 13 crops of the seeding-density time-lapses with 384 spheres)
and adherent NSCs (93 images with 5,831 cells). See the README of that record.

General-purpose tools used by the chapter are released separately:
[qupath-daily](https://github.com/paucabar/qupath-daily) (QuPath scripts and the Cellpose-SAM training template;
DOI [10.5281/zenodo.24628553](https://doi.org/10.5281/zenodo.24628553)) and
[incucyte-fiji-tools](https://github.com/paucabar/incucyte-fiji-tools) (time-lapse stacks from Incucyte exports;
DOI [10.5281/zenodo.24627090](https://doi.org/10.5281/zenodo.24627090)).

## Set-up

1. **Data.** Download both Zenodo records and unpack them into the same folder. Together they give `adherent/`,
   `benchmarks/`, `neurospheres/` and `models/` (the annotated datasets fill `benchmarks/` and
   `neurospheres/density/annotation/`; the analysis record the rest).
2. **Configuration.** Copy `config.example.ini` to `config.ini` and set `data_root` to that folder. Everything the
   scripts write goes below `output_root` (default `outputs/`); the data folder is only read. The `[tools]` entries
   are needed only for the steps that use them.
3. **Environments** (`environments/`, conda; versions as used for the chapter):

   | Environment | Used for |
   |---|---|
   | `analysis.yml` | statistics, profiling, readouts, classical baselines, QC panels |
   | `cpsam.yml` | Cellpose-SAM fine-tuning, evaluation and segmentation (GPU recommended) |
   | `stardist.yml` | StarDist fine-tuning and evaluation (CPU) |

   ```
   conda env create -f environments/analysis.yml
   ```
4. **Other software** (only for the steps that use it):
   - Fiji with TrackMate (tracking, videos; the chapter used TrackMate 8.1.6) — `[tools] fiji`
   - QuPath 0.7.0 with the BIOP Cellpose extension 0.12.1 (QuPath route) — `[tools] qupath`, `qupath_daily`, `cellpose_python`
   - CellProfiler 4.2.8 with the RunCellpose plugin and Docker (adherent pipeline) — `[tools] cellprofiler`,
     `cellprofiler_plugins`; set-up in `docker/SETUP_CELLPROFILER.md`

Scripts are run with `python -I <script>` (isolated mode) from their own folder or from anywhere; each script's
docstring gives its environment, inputs and outputs. Steps that read intermediate results (labels, TrackMate tables,
CellProfiler tables, trained models) use the ones produced in `output_root` when they exist and the deposited copies
otherwise, so every step can also be run on its own.

## 1_benchmarks — segmentation benchmarks

| Step | Script | Env |
|---|---|---|
| Fine-tune Cellpose-SAM | `train_cpsam.py <dataset> [epochs]` (sphere 200; cell_phase, cell_phase-nuc, cell_pooled 400) | cpsam |
| Fine-tune StarDist | `train_stardist.py 100 100 sphere _B3_` | stardist |
| Evaluate Cellpose-SAM | `eval_cpsam.py <dataset>` (pretrained and fine-tuned) | cpsam |
| Evaluate StarDist | `eval_stardist.py stardist_pretrained sphere`, `eval_stardist.py stardist_finetuned sphere`, `eval_stardist_he.py` | stardist |
| Classical baselines | `classical_spheres.py` (thresholding + watershed; random-forest pixel classifier) | analysis |
| Table 2 | `summarise_sphere_benchmark.py` | analysis |
| Epochs (Subheading 4.3) | `epochs_check.py 200` | cpsam |
| Final neurosphere models | `prepare_sphere_all.py`; `density_movies/prepare_density_data.py` → `density_movies/eval_holdout.py` → `density_movies/prepare_final_data.py` | analysis / cpsam |

Datasets (`benchmarks/`, annotated-datasets record): `sphere` (neurosphere benchmark, 10x, 2.48 µm/pixel; test = wells B4 and B6),
`cell_phase` and `cell_phase-nuc` (adherent cells, 20x; test = 3 fields of view), `cell_pooled` (all 93 annotated
adherent images, split for the evaluation model of Subheading 3.2), `sphere_all`, `sphere_dens_*` (training
sets of the final neurosphere models). Models: `models/benchmark/` (`bench_<dataset>` for Cellpose-SAM,
`bench_stardist_sphere/` for StarDist; `bench_sphere_dens_all` is the final neurosphere model). `provenance/` shows
how the datasets were built from the lab's annotation folders (not deposited).

Evaluation uses every image of the test split, IoU thresholds 0.50–0.90 (step 0.05), one-to-one matching;
"mean F1" is the mean over thresholds, then over images. `density_movies/eval_holdout.py` also writes F1 pooled over
the three held-out movie crops (`holdout_eval_pooled.csv`), the values quoted in Subheading 2.2.

## 2_neurospheres — floating neurospheres (seeding-density movies)

Four Incucyte time-lapses (whole-well 4x phase contrast, one well per seeding density: 2.5, 5, 10 and 20 cells/µL;
every 3 h for 138 h; 5.66 µm/pixel) in `neurospheres/density/stacks/`.

| Step | Script | Env |
|---|---|---|
| Segmentation (final neurosphere model, frames upsampled to 2.48 µm/pixel, border objects removed) | `density/segment_movies.py` | cpsam |
| TrackMate: linking = merging distance 180 µm, objects ≥ 30 µm, gap 1 frame | `density/track.py` | — (Fiji) |
| Tracking summary, merge events | `density/tracking_summary.py` | analysis |
| Readouts (counts, size classes, area, fusions per 24 h) | `density/readouts.py` | analysis |
| Fusion QC panel | `density/qc_fusion_sample.py` | analysis |
| Videos of Subheading 2.4 | `density/make_gifs.py` | analysis (+ Fiji with a display) |
| QuPath route (2.3), demonstration | `qupath/run_qupath_pipeline.py` | analysis (+ QuPath) |

The chapter's density results come from the Python segmentation (`density/segment_movies.py`). The QuPath route
demonstrates the workflow of Subheading 2.3 on the same movies (detection with the qupath-daily script, measurement
tables) and compares its per-frame counts with the Python segmentation: objects ≥ 50 µm agree within 3.5 %;
QuPath finds 11–21 % more objects ≥ 150 µm², because it keeps objects touching the image border and, for small
objects on sparse frames, because of the extension's default tiling (see qupath-daily's README).

`density/convert_videos.py` documents how the stacks were made from the Incucyte video exports (not deposited);
the stacks are decoded from a compressed video export and are therefore not lossless raw images, but they are
exactly the input of the chapter's analysis.

## 3_adherent — adherent NSCs

Dataset A (experiment 20251124; main): 3 animals, Control vs BMP4, 9 fields per well, 20x phase contrast every
30 min for 48 h, analysed hourly (5,292 image sets). Dataset B (experiment 20260507; replication): 4 animals, day 3.

| Step | Script | Env |
|---|---|---|
| CellProfiler pipeline (optional: its tables are deposited) | `cellprofiler/run_cellprofiler.py` (`--test` for 3 image sets) | — (CellProfiler + Docker) |
| Focus cross-check (variance of the Laplacian, 6-hourly subset) | `analysis/step0_focus_laplacian.py` | analysis |
| Load tables, dead-cell rule, focus QC | `analysis/step1_load_qc.py` | analysis |
| Time course (counts, area, form factor, branch ends, skeleton length) | `analysis/step2_timecourse.py` | analysis |
| Morphological profiling (48 h, MAP over time) | `analysis/step3_profile.py` | analysis |
| Unsupervised classes (Box 5) | `analysis/step4_clusters.py` | analysis |
| Dataset B (replication) | `analysis/step5_replication_dataset_b.py` | analysis |
| Named features, A vs B | `analysis/step6_named_ratio_a_vs_b.py` | analysis |

Run `step1` before `step2`–`step4` and `step6`.

## Reproducibility checks

The following were rerun from a copy of the two data records with these scripts (Windows 11, RTX 5070) and
compared with the chapter's results:

- Table 2 and all per-image benchmark tables: identical; cell benchmark and density hold-out evaluation: identical.
- Density movies: labels, TrackMate tables (spots and links) and all readout tables identical; plausible fusions
  10/59/100/144 (2.5/5/10/20 cells/µL); videos visually identical (they are screen captures of TrackMate's overlay).
- Adherent: all analysis outputs identical (5,292 image sets, 215,208 cells, 20 image sets excluded for focus);
  CellProfiler test run: 81 cells, 265 features, identical to the deposited tables.

- Training scripts (`train_cpsam.py`, `train_stardist.py`, `epochs_check.py`): checked to run (1 epoch) and to be
  picked up by the evaluation scripts; the chapter's models were not retrained. The deposited models are the ones
  behind the chapter's results; retraining gives similar but not bit-identical models (GPU training is not
  deterministic).

Floating-point results of GPU inference can differ slightly between GPUs and library versions.

## Licence and citation

Code: MIT (`LICENSE`). Data and models: CC-BY 4.0 (see the data records). If you use this code, please cite the
chapter and this repository (`CITATION.cff`, Zenodo DOI of the release).
