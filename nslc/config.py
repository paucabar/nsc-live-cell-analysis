"""Paths shared by all scripts, read from config.ini at the repository root.

Copy config.example.ini to config.ini and set data_root to the folder where the Zenodo data record was unpacked.
Another file can be used by setting the environment variable NSLC_CONFIG to its path.

Only the Python standard library is used, so this works in every environment (cpsam, stardist, analysis).
"""
from __future__ import annotations

import configparser
import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Config:
    data: Path      # unpacked Zenodo data record (read only)
    models: Path    # trained models (by default data/models)
    out: Path       # everything the scripts write goes below this folder
    fiji: str       # Fiji executable (TrackMate steps)
    qupath: str     # QuPath console executable (QuPath route)
    cellprofiler: str          # CellProfiler executable (adherent pipeline)
    cellprofiler_plugins: str  # CellProfiler-plugins active_plugins folder (RunCellpose)
    qupath_daily: str          # qupath-daily scripts (v1.0.0), for the QuPath route
    cellpose_python: str       # Python of the Cellpose 4 environment, for QuPath's BIOP extension

    def output(self, *parts: str) -> Path:
        """Output folder below output_root, created if needed."""
        p = self.out.joinpath(*parts)
        p.mkdir(parents=True, exist_ok=True)
        return p


def load_config(path: str | os.PathLike | None = None) -> Config:
    path = Path(path or os.environ.get("NSLC_CONFIG") or REPO_ROOT / "config.ini")
    if not path.exists():
        raise SystemExit(f"Config file not found: {path}\n"
                         f"Copy config.example.ini to config.ini and set data_root (see README.md).")
    cp = configparser.ConfigParser(interpolation=configparser.ExtendedInterpolation())
    cp.read(path, encoding="utf-8")

    def resolve(value: str) -> Path:
        p = Path(value).expanduser()
        return p if p.is_absolute() else (path.parent / p).resolve()

    paths = cp["paths"]
    data = resolve(paths["data_root"])
    tools = cp["tools"] if cp.has_section("tools") else {}
    return Config(
        data=data,
        models=resolve(paths.get("models_root", str(data / "models"))),
        out=resolve(paths.get("output_root", "outputs")),
        fiji=tools.get("fiji", ""),
        qupath=tools.get("qupath", ""),
        cellprofiler=tools.get("cellprofiler", ""),
        cellprofiler_plugins=tools.get("cellprofiler_plugins", ""),
        qupath_daily=tools.get("qupath_daily", ""),
        cellpose_python=tools.get("cellpose_python", ""),
    )
