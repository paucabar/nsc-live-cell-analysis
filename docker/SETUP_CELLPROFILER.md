# CellProfiler 4 + RunCellpose (Cellpose-SAM / v4) + GPU via Docker — Windows setup

How the CellProfiler pipeline of the adherent case study (`3_adherent/cellprofiler/`) was run: CellProfiler 4.2.8
with the RunCellpose plugin, running Cellpose-SAM 4.0.6 inside a Docker container on the GPU. All steps were
verified on the reference machine listed at the end. Paths written as `<USER>`, `<REPOS>` or `<VS_BUILD_TOOLS>`
are machine-specific; `docker/` is this folder of the repository.

On Linux or macOS, or with a GPU older than the RTX 50 series, the official RunCellpose Docker images and a standard
CellProfiler installation are usually enough; the steps below solve Windows- and Blackwell-specific problems.

**Which steps you need.** The chapter's headless runs used the official CellProfiler 4.2.8 Windows installer
(`CellProfiler.exe -c -r ... --plugins-directory ...`), which brings its own Python; with it, Steps 1–5 (a conda
installation of CellProfiler) can be skipped. Steps 6–10 (plugins, the `runcellpose.py` patch, the Docker images
and the RunCellpose settings) are needed either way.

---

## Architecture overview

**Why this is more complex than a normal install:**

- CellProfiler requires `javabridge`, a C extension that must be compiled against a specific numpy version (1.x).
- Cellpose 4.x requires numpy ≥ 2.0 — incompatible with javabridge in the same Python env.
- The RunCellpose plugin's Python mode cannot point to a different Python executable.
- **Solution:** CellProfiler runs in a conda env with numpy 1.x; cellpose runs in a Docker container isolated from that env.

```
CellProfiler (conda: cellprofiler)
  └─ RunCellpose plugin (Docker mode)
       └─ Docker container: cellpose-custom:4.0.6-cu128
            └─ GPU via --gpus all (requires WSL 2 + NVIDIA runtime)
```

---

## Prerequisites

Install these before starting:

1. **Anaconda or Miniconda** — Python 3.x base, conda package manager
2. **Visual Studio Build Tools** (C++ workload) — needed to compile javabridge from source
   - Download from visualstudio.microsoft.com → "Build Tools for Visual Studio"
   - Install the **"Desktop development with C++"** workload
   - Note the path to `vcvarsall.bat` (e.g. `C:\Program Files (x86)\Microsoft Visual Studio\<year>\BuildTools\VC\Auxiliary\Build\vcvarsall.bat`)
3. **Docker Desktop** with WSL 2 backend — https://www.docker.com/products/docker-desktop
   - During install: enable WSL 2 integration
   - After install: Settings → Resources → WSL Integration → enable your Ubuntu distro
4. **NVIDIA GPU driver** — install latest from nvidia.com for your GPU
   - WSL 2 uses the Windows driver; no separate Linux driver needed inside WSL

---

## Step 1 — Create the conda environment

```
conda create -n cellprofiler python=3.9 -y
conda install -n cellprofiler -c conda-forge "openjdk=11" -y
```

Pin numpy to 1.24.4 **before** installing anything else (later steps must not upgrade it):

```
<USER>\anaconda3\envs\cellprofiler\python.exe -m pip install "numpy==1.24.4"
```

**Do NOT install cellpose in this env.** The numpy ABI conflict will silently break javabridge at runtime with:
`ValueError: numpy.dtype size changed, may indicate binary incompatibility. Expected 96 from C header, got 88 from PyObject`

---

## Step 2 — Patch the CellProfiler wheel

CellProfiler 4.2.8.1 declares `mysqlclient==1.4.6` as a dependency. No pre-built Windows wheel exists for this old version, and the build requires a VS version that is no longer recognized.

**Fix:** edit the wheel's `METADATA` to remove that line.

1. Download `cellprofiler-4.2.8.1-py3-none-any.whl` from PyPI.
2. Rename the file to `.zip` and open it.
3. Navigate to `cellprofiler-4.2.8.1.dist-info\METADATA`.
4. Delete the line: `Requires-Dist: mysqlclient==1.4.6`
5. Save, rename back to `.whl`.

Keep the patched wheel for reinstalls.

---

## Step 3 — Build javabridge and install CellProfiler

javabridge must be compiled from source against numpy 1.24.4. This requires:
- MSVC compiler environment (`vcvarsall.bat x64`)
- `JAVA_HOME` and `JDK_HOME` both pointing to the openjdk 11 in the conda env
- `SETUPTOOLS_USE_DISTUTILS=stdlib` (setuptools ≥78 removes distutils; this restores it)
- `--no-build-isolation` (prevents pip from downloading numpy 2.x into a fresh build sandbox)

Save the following as `install_cp.bat`, adapt the paths, and run it from a normal cmd window (not conda-activated):

```bat
@echo off
call "<VS_BUILD_TOOLS>\VC\Auxiliary\Build\vcvarsall.bat" x64
set PATH=<VS_INSTALLER_DIR>;%PATH%
set JAVA_HOME=<USER>\anaconda3\envs\cellprofiler\Library\lib\jvm
set JDK_HOME=<USER>\anaconda3\envs\cellprofiler\Library\lib\jvm
set SETUPTOOLS_USE_DISTUTILS=stdlib
"<USER>\anaconda3\envs\cellprofiler\python.exe" -m pip install --no-build-isolation "<PATH_TO>\cellprofiler-4.2.8.1-py3-none-any.whl"
```

Run it:
```
cmd /c "<PATH_TO>\install_cp.bat"
```

---

## Step 4 — Set JAVA_HOME persistently in the conda env

javabridge's `find_jdk()` checks `JDK_HOME` at runtime, not just `JAVA_HOME`. Both must be set every time CellProfiler launches. The cleanest way is to bake them into the conda env:

```
conda env config vars set -n cellprofiler ^
  JAVA_HOME="<USER>\anaconda3\envs\cellprofiler\Library\lib\jvm" ^
  JDK_HOME="<USER>\anaconda3\envs\cellprofiler\Library\lib\jvm"
```

Verify the env is intact:
```
conda run -n cellprofiler python -c "import cellprofiler; import javabridge; import numpy; import scipy; print(cellprofiler.__version__, numpy.__version__, scipy.__version__)"
```
Expected: `4.2.8.1  1.24.4  1.9.0`

---

## Step 5 — Create the CellProfiler launch batch file

Do **not** launch CellProfiler via `conda run` (it swallows stdout/stderr and the GUI never appears). Do not call `cellprofiler.exe` directly (javabridge RuntimeError without JAVA_HOME). Use this batch file instead:

```bat
@echo off
cd /d <USER>
set JAVA_HOME=<USER>\anaconda3\envs\cellprofiler\Library\lib\jvm
set JDK_HOME=<USER>\anaconda3\envs\cellprofiler\Library\lib\jvm
"<USER>\anaconda3\envs\cellprofiler\python.exe" -m cellprofiler
pause
```

The `cd /d <USER>` is required — CellProfiler calls `os.path.relpath()` at startup; if the cwd is on a different drive than the user home, this crashes with a `ValueError`.

Save as `<USER>\launch_cp.bat`. Double-click to launch, or from PowerShell:
```powershell
Start-Process cmd -ArgumentList "/k", "<USER>\launch_cp.bat"
```

---

## Step 6 — Install CellProfiler-plugins

Clone the CellProfiler-plugins repo:
```
cd <REPOS>
git clone https://github.com/CellProfiler/CellProfiler-plugins.git
```

In CellProfiler: Edit → Preferences → CellProfiler plugins directory → set to `<REPOS>\CellProfiler-plugins\active_plugins`

---

## Step 7 — Patch runcellpose.py (numpy._core compatibility)

Cellpose (numpy 2.x inside Docker) serialises `_seg.npy` files using pickle that references `numpy._core`, a module that only exists in numpy 2.x. CellProfiler's numpy 1.x cannot unpickle these files without a shim.

**Edit `<REPOS>\CellProfiler-plugins\active_plugins\runcellpose.py`.**

At the top of the file, immediately after `import numpy`, add:

```python
# Cellpose (numpy 2.x) serialises _seg.npy using pickle that references numpy._core,
# which does not exist in numpy 1.x. Shim it to numpy.core so unpickling succeeds.
if not hasattr(numpy, '_core'):
    import sys
    for _mod_name in list(sys.modules):
        if _mod_name == 'numpy.core' or _mod_name.startswith('numpy.core.'):
            sys.modules[_mod_name.replace('numpy.core', 'numpy._core', 1)] = sys.modules[_mod_name]
    numpy._core = numpy.core
```

This is a no-op on numpy 2.x (where `numpy._core` already exists).

---

## Step 8 — Build custom Docker images

### Why custom images are needed (GPU-dependent)

The official cellpose 4.0.6 container uses PyTorch+cu118 (CUDA 11.8), which only supports up to sm_90 (Hopper). **RTX 5000-series (Blackwell, sm_120) requires cu128.**

| GPU generation | Compute capability | Needs custom image? |
|---|---|---|
| RTX 5000 series (Blackwell) | sm_120 | **Yes — cu128** |
| RTX 4000 series (Ada) | sm_89 | No — official image works |
| RTX 3000 series (Ampere) | sm_86 | No — official image works |
| RTX 2000 series (Turing) | sm_75 | No — official image works |

For non-Blackwell GPUs, skip to "Register images in plugin" below and use the official image.

### Build the custom images

The Dockerfiles are `docker/Dockerfile.custom` and `docker/Dockerfile.pretrained` in this repository. In the
repository copy, PyTorch is pinned to the version that was in the image used for the chapter (2.11.0+cu128).

**`Dockerfile.custom`** — no bundled weights (~8.4 GB), use with custom models:
```dockerfile
FROM nvidia/cuda:12.8.0-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip libgl1-mesa-glx libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --upgrade pip

# cu128 builds are needed for Blackwell (sm_120); pinned to the version used for the chapter
RUN pip3 install "torch==2.11.0" torchvision --index-url https://download.pytorch.org/whl/cu128

# packaging must be installed explicitly: fastremap (cellpose dep) imports it but it's not declared
RUN pip3 install packaging cellpose==4.0.6

WORKDIR /data
```

**`Dockerfile.pretrained`** — cpsam weights pre-downloaded (~9.5 GB), use with cpsam pretrained model:
```dockerfile
FROM cellpose-custom:4.0.6-cu128

# Pre-download cpsam weights at build time (gpu=False -- GPU unavailable during docker build)
RUN python3 -c "from cellpose import models; models.CellposeModel(model_type='cpsam', gpu=False)"
```

Build (requires Docker Desktop running, WSL 2 backend active):
```
cd docker
docker build -f Dockerfile.custom -t cellpose-custom:4.0.6-cu128 .
docker build -f Dockerfile.pretrained -t cellpose-pretrained:4.0.6-cu128 .
```

These images are local only — **rebuild after a Docker Desktop reset or fresh machine setup.**

### Register images in the plugin

In `<REPOS>\CellProfiler-plugins\active_plugins\runcellpose.py`, find `CELLPOSE_DOCKERS` and update the `'v4'` entry to list the custom images first:

```python
CELLPOSE_DOCKERS = {
    ...
    'v4': ["cellpose-pretrained:4.0.6-cu128",
           "cellpose-custom:4.0.6-cu128",
           "cellprofiler/runcellpose_with_pretrained:4.0.6"]  # official fallback
}
```

This change is machine-local — do not push it to a fork.

---

## Step 9 — Configure the RunCellpose module

In CellProfiler, when adding a RunCellpose module:

- **Run in**: Docker
- **Cellpose version**: v4
- **Docker image**: `cellpose-pretrained:4.0.6-cu128` (cpsam) or `cellpose-custom:4.0.6-cu128` (custom model)
- **Model**: `cpsam` for pretrained, or `custom` for your own model
  - **Important:** `custom` must be selected from the **Model** dropdown — NOT from the Docker image dropdown
  - When `custom` is selected, two additional fields appear below "Supply nucleus image?": model directory and model filename

---

## Step 10 — Verify GPU access

Run a minimal pipeline with one image. In the CellProfiler log window (or the cmd window where you launched it), you should see Docker output including a line confirming cellpose is running on `cuda:0`.

To check GPU visibility inside the container independently:
```
docker run --gpus all cellpose-custom:4.0.6-cu128 python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## Reference machine

| Component | Value |
|---|---|
| OS | Windows 11 Enterprise |
| GPU | RTX 5070 (Blackwell sm_120) |
| Driver | 576.88 |
| CUDA (host) | 12.9 |
| Docker Desktop | 4.59.0, WSL 2 backend |
| PyTorch (container) | 2.11.0+cu128 |
| CellProfiler | 4.2.8.1 |
| numpy (conda env) | 1.24.4 |
| Python (conda env) | 3.9 |
| VS Build Tools | VS 2026 / v18 |

---

## Running the chapter pipeline

With the steps above done and Docker Desktop running, set `[tools] cellprofiler` (the CellProfiler executable, or
`<USER>\launch_cp.bat`-style wrapper) and `cellprofiler_plugins` in `config.ini`, then:

```
cd 3_adherent/cellprofiler
python -I run_cellprofiler.py --test   # 3 image sets, checks the whole set-up
python -I run_cellprofiler.py          # all 5,292 hourly image sets in 4 batches (about 20 GPU hours on the reference machine)
```
