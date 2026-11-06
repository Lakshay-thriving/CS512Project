# Cardiac Function Prediction from Echocardiography Videos with Missing Frames

## 1. Overview

Echocardiography is the most widely used imaging modality for evaluating cardiac function. A key clinical measurement is **Left Ventricular Ejection Fraction (LVEF, or EF)** — the percentage of blood ejected from the left ventricle with each heartbeat.

In practice, echocardiography acquisitions frequently suffer from **missing or dropped frames** due to probe movement, patient breathing, signal interference, or low frame-rate settings. Standard video-based deep learning models assume complete, uniformly sampled temporal sequences and can degrade significantly when frames are absent.

This project investigates whether a **missing-frame-aware temporal model** can maintain EF prediction accuracy under varying levels of frame dropout, compared to conventional 3-D video models that expect complete sequences.

## 2. Research Objectives

1. **Baseline EF prediction** — Train a standard 3-D CNN on complete echocardiography video clips and establish reference accuracy.
2. **Missing-frame robustness** — Evaluate how prediction quality degrades as increasing percentages of frames are synthetically removed (0%, 10%, 25%, 50%, 75%).
3. **Missing-frame-aware model** — Develop a temporal model (based on the Mamba state-space architecture) that receives an explicit binary mask indicating which frames are present, enabling it to handle irregular temporal inputs.
4. **Comparative analysis** — Quantify the accuracy gap between the baseline and the proposed model across all missing-frame conditions.

> **Status:** The dataset pipeline, missing-frame simulation, and ED/ES tracing utilities are implemented and tested. Model architectures, training loops, and experiment infrastructure are **planned but not yet implemented**.

## 3. Dataset

### EchoNet-Dynamic

This project uses the [EchoNet-Dynamic](https://echonet.github.io/dynamic/) dataset from Stanford University:

- ~10,030 de-identified apical-4-chamber echocardiography videos (AVI format).
- Per-video annotations: Ejection Fraction (EF), End-Systolic Volume (ESV), End-Diastolic Volume (EDV).
- Official train/validation/test split.
- Expert left-ventricular contour tracings at two cardiac phases per video.

### Obtaining the dataset

The dataset is **not included in this repository**. It must be obtained separately from the [EchoNet-Dynamic website](https://echonet.github.io/dynamic/) under its applicable data use agreement.

### Expected directory structure

After downloading and extracting, place the dataset so the project can find it at:

```
echonet-mamba/
└── data/
    └── raw/
        └── EchoNet-Dynamic/
            ├── FileList.csv
            ├── VolumeTracings.csv
            └── Videos/
                ├── 0X100009310A3BD7FC.avi
                ├── 0X1002E8FBACD08477.avi
                └── ... (~10,030 .avi files)
```

### Key CSV files

| File | Purpose |
|------|---------|
| `FileList.csv` | Video metadata — columns include `FileName`, `EF`, `ESV`, `EDV`, `NumberOfFrames`, `FPS`, `Split` (TRAIN/VAL/TEST) |
| `VolumeTracings.csv` | Expert LV contour tracings — columns: `FileName`, `X1`, `Y1`, `X2`, `Y2`, `Frame`. Each row is one line segment of a contour for a specific video and frame |

### Configuring the dataset path

The dataset loader (`src/dataset.py`) accepts `data_dir` as a constructor argument pointing to the directory containing `FileList.csv` and `Videos/`. Scripts default to `data/raw/EchoNet-Dynamic/` relative to the project root. Override via command-line arguments:

```bash
python scripts/inspect_dataset.py --data-dir /path/to/EchoNet-Dynamic
```

## 4. Current Implementation

### Dataset loading and clip extraction — `src/dataset.py`

`EchoNetDataset` is a PyTorch `Dataset` that:

- Reads `FileList.csv` and filters by split (TRAIN, VAL, or TEST).
- Loads AVI videos frame-by-frame using OpenCV (BGR → RGB conversion).
- Extracts a fixed-length clip of **32 frames** with a temporal stride of **2** (i.e., every other frame from a 64-frame window).
- For training: random start position. For validation/test: deterministic center crop.
- If the video is shorter than required, pads by repeating the last frame.
- Normalizes pixel values to [0, 1] and returns tensors of shape `(C, T, H, W)` = `(3, 32, H, W)`.
- Returns a tuple: `(clip_tensor, ef_value, video_filename)`.

### ED/ES tracing processing — `src/tracings.py`

`get_ed_es_indices()` estimates End-Diastole (ED) and End-Systole (ES) frame indices from expert contour tracings:

1. Loads `VolumeTracings.csv` and filters rows for the target video.
2. For each traced frame, collects unique (x, y) points from line-segment endpoints.
3. Sorts points by angle around their centroid to form a closed polygon.
4. Computes the enclosed area using the shoelace formula.
5. Assigns ED to the frame with the **larger** LV cavity area and ES to the frame with the **smaller** area.
6. Marks the mapping as **invalid** if fewer than two frames have valid polygons, or if the relative area difference is ≤1%.

> **Important limitation:** The centroid-angle sorting assumes a roughly convex contour shape. This heuristic works well for the mostly convex LV boundaries in EchoNet-Dynamic but is not a clinically validated ED/ES identification method. Any reported agreement numbers from internal testing use the same geometric heuristic and therefore do not constitute independent clinical validation.

### ED/ES validation script — `scripts/validate_ed_es.py`

Compares the area-based ED/ES inference against the official tracing frame indices:

- Samples a configurable number of videos.
- Computes both official and predicted ED/ES assignments using the same geometric method.
- Reports agreement statistics (exact match, within-N-frame tolerance, mean absolute error).

### Missing-frame simulation — `src/missing_frames.py`

`simulate_missing_frames()` synthetically removes frames from a video clip:

- **Input:** A tensor of shape `(C, T, H, W)` and a missing percentage (0–100).
- **Missing count:** `round(T × percentage / 100)`, clamped to [0, T].
- **Frame selection:** Uniform random selection without replacement, using `numpy.random.default_rng(seed)` for reproducibility.
- **Replacement:** Selected frames are **zero-filled** (all pixel values set to 0).
- **Mask:** Returns a 1-D integer tensor of length T: `1` = frame available, `0` = frame missing.
- **Input safety:** The original tensor is not modified; a clone is returned.

Supported missing percentages: **0%, 10%, 25%, 50%, 75%, 100%** (any value in [0, 100] is accepted).

> **Limitation:** Zero-filling is a simple synthetic simulation of missing data. Real-world frame loss may exhibit temporal correlation, partial corruption, or non-uniform dropout patterns not captured by this approach.

### Device selection — `src/device.py`

`get_device()` selects the best available PyTorch device in priority order: CUDA → MPS (Apple Silicon) → CPU.

`device_summary()` returns a dictionary describing available hardware.

### Utility scripts

| Script | Purpose |
|--------|---------|
| `scripts/check_environment.py` | Verifies Python version, installed packages, GPU availability, and dataset presence |
| `scripts/inspect_dataset.py` | Explores dataset statistics — video counts, frame counts, EF distribution, split sizes |
| `scripts/test_dataloader.py` | Quick smoke test of the `EchoNetDataset` — loads a batch and prints shapes |
| `scripts/validate_ed_es.py` | Compares area-based ED/ES inference against official tracing frames |
| `scripts/visualize_missing_frames.py` | Generates a side-by-side visualization of original and missing-frame clips |
| `scripts/visualize_samples.py` | Renders sample video frames and dataset statistics |

## 5. Project Structure

```
echonet-mamba/
├── .gitignore
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── dataset.py              EchoNet-Dynamic PyTorch Dataset
│   ├── device.py               Automatic device selection
│   ├── missing_frames.py       Missing-frame simulation
│   └── tracings.py             ED/ES tracing processing
├── scripts/
│   ├── check_environment.py    Environment verification
│   ├── inspect_dataset.py      Dataset exploration
│   ├── test_dataloader.py      Dataloader smoke test
│   ├── validate_ed_es.py       ED/ES validation
│   ├── visualize_missing_frames.py  Missing-frame visualization
│   └── visualize_samples.py    Sample visualization
└── tests/
    ├── test_dataset.py         Dataset loading tests
    ├── test_missing_frames.py  Missing-frame simulation tests
    ├── test_tracings.py        ED/ES tracing tests
    └── test_validation_logic.py  Validation logic tests
```

**Not tracked in Git** (excluded by `.gitignore`):

```
data/                   Dataset files (obtain separately)
.venv/                  Python virtual environment
outputs/                Generated visualizations and reports
checkpoints/            Model weights (when training is implemented)
__pycache__/            Python bytecode caches
.pytest_cache/          Pytest caches
```

## 6. Installation and Setup

### Prerequisites

- Python 3.11 (recommended; 3.10+ should work)
- Git
- ~12 GB disk space for the EchoNet-Dynamic dataset

### Setup

```bash
# Clone the repository
git clone https://github.com/Lakshay-thriving/CS512Project.git
cd CS512Project

# Create and activate a virtual environment
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

# Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **GPU users (CUDA):** The default `requirements.txt` pins CPU-only PyTorch builds. For GPU support, replace the `torch` and `torchvision` lines with the appropriate CUDA wheels from [pytorch.org](https://pytorch.org/get-started/locally/).

### Dataset placement

Download EchoNet-Dynamic from [echonet.github.io/dynamic](https://echonet.github.io/dynamic/) and extract it:

```
CS512Project/data/raw/EchoNet-Dynamic/
├── FileList.csv
├── VolumeTracings.csv
└── Videos/
```

### Environment verification

```bash
python scripts/check_environment.py
```

A successful run prints **✓ Environment is READY for deep learning** and exits with code 0.

## 7. Running the Project

### Inspect the dataset

```bash
python scripts/inspect_dataset.py --data-dir data/raw/EchoNet-Dynamic
```

### Test the dataloader

```bash
python scripts/test_dataloader.py
```

### Validate ED/ES frame identification

```bash
python scripts/validate_ed_es.py --data-dir data/raw/EchoNet-Dynamic --samples 100
```

### Visualize missing-frame simulation

```bash
python scripts/visualize_missing_frames.py --missing-perc 25 --seed 42
```

### Check device availability

```bash
python src/device.py
```

## 8. Testing

Run the full test suite:

```bash
python -m pytest tests/ -v
```

**Latest verified result: 33 passed, 0 failed** (verified 2024-11-07).

### Test coverage

| Test file | Tests | What is covered |
|-----------|-------|-----------------|
| `test_dataset.py` | 3 | Split filtering, output tensor shape and value range, short-video padding |
| `test_missing_frames.py` | 25 | 0%/10%/25%/50%/75%/100% missing; mask correctness; reproducibility; input preservation; invalid input handling |
| `test_tracings.py` | 3 | Area-based ED/ES identification; ambiguous-area rejection; missing-tracing handling |
| `test_validation_logic.py` | 2 | End-to-end validation with perfect match; single-frame (skip) handling |

## 9. Planned Work / Roadmap

The following components are **planned but not yet implemented**:

### Experiment infrastructure (Day 4)
- [ ] Configuration management (`configs/default.yaml`, `src/config.py`)
- [ ] Experiment logger (`src/logger.py`)
- [ ] Checkpoint manager (`src/checkpoint.py`)
- [ ] Evaluation metrics module (`src/metrics.py`)
- [ ] Integration smoke tests

### Baseline model (Day 5–6)
- [ ] R3D-18 (3-D ResNet) for EF regression
- [ ] Training and evaluation loops
- [ ] Baseline performance on complete videos

### Comparison model
- [ ] R(2+1)D-18 variant (if retained in the research plan)

### Proposed model (Day 7–10)
- [ ] Missing-frame-aware temporal Mamba model
- [ ] Frame encoder (lightweight 2-D CNN)
- [ ] Temporal backbone (Mamba SSM with binary mask embedding)
- [ ] Regression head

### Experiments (Day 11–14)
- [ ] Training under each missing-frame percentage
- [ ] Cross-condition evaluation
- [ ] Statistical comparison of baseline vs. proposed model

### Analysis and reporting (Day 15–17)
- [ ] Robustness curves (accuracy vs. missing percentage)
- [ ] Visualization of model behavior on missing-frame inputs
- [ ] Final project report

## 10. Reproducibility, Limitations, and Research Notes

### Random seeds
- Missing-frame simulation accepts a `seed` parameter for reproducible frame selection.
- Dataset clip extraction uses Python's `random` module (seed not yet globally controlled — planned for Day 4 infrastructure).

### Current limitations
1. **Synthetic missingness only** — Frame dropout is simulated by zero-filling uniformly selected frames. Real clinical frame loss may be temporally correlated or partial.
2. **No learned imputation** — Missing frames are replaced with zeros rather than interpolated or predicted.
3. **ED/ES heuristic** — The area-based ED/ES identification uses centroid-angle polygon sorting, which assumes roughly convex LV contours. This has not been validated against independent clinical annotations.
4. **Single dataset** — All development uses EchoNet-Dynamic. Generalization to other echocardiography datasets has not been tested.
5. **CPU-only defaults** — The pinned dependencies use CPU-only PyTorch. GPU training requires manual dependency adjustment.

## 11. License and Citation

> **Note:** A project license has not yet been established. The license and appropriate dataset citations should be finalized before any public release.

The EchoNet-Dynamic dataset is subject to its own [data use agreement](https://echonet.github.io/dynamic/). If you use the dataset, cite the original publication:

> Ouyang, D., He, B., Ghorbani, A., et al. "Video-based AI for beat-to-beat assessment of cardiac function." *Nature*, 580, 252–256 (2020). https://doi.org/10.1038/s41586-020-2145-8
