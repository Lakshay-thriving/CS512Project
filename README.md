# Cardiac Function Prediction from Echocardiography Videos with Missing Frames

## 1. Overview

Echocardiography is the most widely used imaging modality for evaluating cardiac function. A key clinical measurement is **Left Ventricular Ejection Fraction (LVEF, or EF)** — the percentage of blood ejected from the left ventricle with each heartbeat.

In practice, echocardiography acquisitions frequently suffer from **missing or dropped frames** due to probe movement, patient breathing, acoustic shadow, signal interference, or low frame-rate settings. Standard video-based deep learning models assume complete, uniformly sampled temporal sequences and can degrade significantly when frames are absent.

This project investigates whether a **missing-frame-aware temporal model** can maintain EF prediction accuracy under varying levels of frame dropout, compared to conventional 3-D video models that expect complete sequences.

## 2. Research Objectives

1. **Baseline EF prediction** — Train the EchoNet-Dynamic R(2+1)D-18 EF regressor on complete echocardiography video clips and establish reference accuracy.
2. **Missing-frame robustness** — Evaluate how prediction quality degrades as increasing percentages of frames are synthetically removed (0%, 10%, 25%, 50%, 75%).
3. **Missing-frame-aware model** — Develop a temporal model (based on the Mamba state-space architecture) that receives an explicit binary mask indicating which frames are present, enabling it to handle irregular temporal inputs.
4. **Comparative analysis** — Quantify the accuracy gap between the baseline and the proposed model across all missing-frame conditions.

> **Status (November 2026):** The official R(2+1)D-18 EF baseline, missing-frame-aware Mamba, and paired official TEST evaluation are complete. The original Mamba is the main proposed model. A later phase-consistency loss was tested with a matched control and showed no clear overall benefit; see [phase-consistency results](experiments/phase_consistency/RESULTS.md). Aggregate results and the original models' best weights are included (weights via Git LFS). The EchoNet dataset and upstream source must be obtained separately.

For a requirement-by-requirement account of what is published and what remains
unmet, see [Assignment status](ASSIGNMENT_STATUS.md).

### Current EF results

The main comparison uses one 32-frame, stride-2 clip per official TEST video
(1,276 videos). Missing frames are **removed**, leaving a shorter clip; both
models see the same clip and missing mask. The baseline's complete-clip MAE was
**4.264 EF points** and the original Mamba's was **4.926**. At 75% consecutive
missing frames, MAE was **9.511** for the baseline and **6.096** for the
original Mamba. Full condition metrics are in `paired_test/metrics.csv` when
the saved evaluation artifact is available locally. Additional experiments,
including the 261-video exact ED/ES position subset, are described in
[phase-consistency results](experiments/phase_consistency/RESULTS.md).

## 3. Dataset

### EchoNet-Dynamic

This project uses the [EchoNet-Dynamic](https://echonet.github.io/dynamic/) dataset from Stanford University:

- ~10,030 de-identified apical-4-chamber echocardiography videos (AVI format).
- Per-video annotations: Ejection Fraction (EF), End-Systolic Volume (ESV), End-Diastolic Volume (EDV).
- Official train/validation/test split.
- Expert left-ventricular contour tracings at two cardiac phases per video.

### Obtaining the dataset

The dataset is **not included in this repository**. It must be obtained separately from the [EchoNet-Dynamic website](https://echonet.github.io/dynamic/) under its applicable data use agreement. The upstream implementation should likewise be obtained from [echonet/dynamic](https://github.com/echonet/dynamic); its bundled license notice restricts redistribution.

### Expected directory structure

For the completed EF experiments, place the extracted dataset at the project
root (or pass its location with `--data`):

```
CS512Project/
└── EchoNet-Dynamic/
    ├── FileList.csv
    ├── VolumeTracings.csv
    └── Videos/
        └── ... (~10,030 .avi files)
```

### Key CSV files

| File | Purpose |
|------|---------|
| `FileList.csv` | Video metadata — columns include `FileName`, `EF`, `ESV`, `EDV`, `NumberOfFrames`, `FPS`, `Split` (TRAIN/VAL/TEST) |
| `VolumeTracings.csv` | Expert LV contour tracings — columns: `FileName`, `X1`, `Y1`, `X2`, `Y2`, `Frame`. Each row represents one line segment of an expert contour for a specific video and frame |

### Configuring the dataset path

The original helper scripts use `--data-dir`, while the completed EF training
and evaluation scripts use `--data` (or `DATA_DIR` in their shell launchers).
The older loader in `src/dataset.py` also accepts a direct path:

- **In code:** The dataset loader (`src/dataset.py`) requires a `data_dir` argument passed to `EchoNetDataset(data_dir=...)`. This must point to the folder containing both `FileList.csv` and the `Videos/` directory.
- **In older CLI scripts:**
  - `scripts/inspect_dataset.py`, `scripts/validate_ed_es.py`, `scripts/visualize_missing_frames.py`, and `scripts/visualize_samples.py` accept the `--data-dir` argument to specify custom dataset paths.
  - `scripts/test_dataloader.py` uses a fixed default path of `data/raw/EchoNet-Dynamic/` relative to the repository root.

For the main EF experiments, use `--data EchoNet-Dynamic` when running from the
project root. The older visualization scripts can still use `--data-dir`.

## 4. Current Implementation

### Dataset loading and clip extraction — `src/dataset.py`

`EchoNetDataset` is a PyTorch `Dataset` that:

- Reads `FileList.csv` and filters by split (`"TRAIN"`, `"VAL"`, or `"TEST"`).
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
4. Computes the enclosed cavity area using the shoelace formula.
5. Assigns ED to the frame with the **larger** LV cavity area and ES to the frame with the **smaller** area.
6. Marks the mapping as **invalid** if fewer than two frames have valid polygons, or if the relative area difference is ≤1%.

> **Important distinction:** The official EchoNet-Dynamic dataset provides expert contour tracings for two frames per video, but it does not supply categorical labels indicating which frame is ED and which is ES. Our centroid-angle polygon and shoelace area calculation is a **geometric estimation heuristic**. It assumes a roughly convex LV contour shape, which holds well for apical-4-chamber views, but this heuristic is **not** an independent clinical validation method.

### ED/ES validation script — `scripts/validate_ed_es.py`

Compares the area-based ED/ES inference against official tracing frame records:

- Samples a configurable number of videos from `VolumeTracings.csv`.
- Runs the geometric area heuristic to assign predicted ED/ES frames.
- Checks whether the inferred frame indices correspond to the traced frames and reports internal consistency statistics (exact agreement, within-N-frame tolerance, mean absolute error).
- **Note:** Because this script compares the heuristic against the tracing frames using the same geometric principles, high agreement numbers represent **internal algorithmic consistency**, not independent clinical diagnostic validation by a panel of cardiologists.

### Missing-frame simulation — `src/missing_frames.py`

The completed EF comparison uses `make_mask()` and **removal**: missing frames
are deleted, and the Mamba receives the original clip positions of the frames
that remain. `simulate_missing_frames()` is an earlier helper that uses zero
filling instead:

- **Input:** A tensor of shape `(C, T, H, W)` and a missing percentage (0–100).
- **Missing count:** `round(T × percentage / 100)`, clamped to [0, T].
- **Frame selection:** Uniform random selection without replacement, using `numpy.random.default_rng(seed)` for reproducibility.
- **Replacement:** Selected frames are **zero-filled** (all pixel values set to 0).
- **Mask:** Returns a 1-D integer tensor of length T: `1` = frame available, `0` = frame missing.
- **Input safety:** The original tensor is not modified; a clone is returned.

Supported missing percentages: **0%, 10%, 25%, 50%, 75%, 100%** (any value in [0, 100] is accepted).

> **Limitation:** Zero-filling is a synthetic simulation of missing temporal data. Real-world echocardiographic dropouts may exhibit temporal burst patterns, partial frame corruption, or probe motion artifacts that uniform zero-filling does not replicate.

The main experiment also includes consecutive missing blocks; its metrics are
from the removal setting. Zero filling, repetition, and interpolation were
separate supplementary input-mode checks. Aggregate tables and plots are in
`outputs/`; per-video predictions, video identifiers, and dataset files are
not published.

### Device selection — `src/device.py`

`get_device()` dynamically queries PyTorch for hardware accelerators in priority order:
1. **CUDA** (`torch.cuda.is_available()`): NVIDIA GPUs.
2. **MPS** (`torch.backends.mps.is_available()`): Apple Silicon GPUs (macOS).
3. **CPU** (fallback): Standard host processor.

`device_summary()` returns a dictionary describing available hardware, GPU model name, and compute capability.

> **Hardware note:** Supporting CUDA and MPS in code does not guarantee GPU execution. The default `requirements.txt` installs a CPU-only PyTorch build (`+cpu`). On systems with an NVIDIA GPU, users must install a CUDA-compatible PyTorch build for CUDA detection to succeed.

### Utility scripts

| Script | Purpose |
|--------|---------|
| `scripts/check_environment.py` | Verifies Python/PyTorch versions, device detection, tensor ops, forward/backward passes, and optimizer parameter updates |
| `scripts/inspect_dataset.py` | Explores dataset statistics — video counts, frame counts, EF distribution, split sizes |
| `scripts/test_dataloader.py` | Quick smoke test of `EchoNetDataset` — loads batches and asserts tensor dimensions |
| `scripts/validate_ed_es.py` | Evaluates internal consistency of geometric ED/ES inference against `VolumeTracings.csv` |
| `scripts/visualize_missing_frames.py` | Generates side-by-side PNGs comparing original and missing-frame video clips |
| `scripts/visualize_samples.py` | Renders a grid of sample video frames and overlays EF metadata |

## 5. Project Structure

```
echonet-mamba/
├── .gitignore
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── dataset.py              EchoNet-Dynamic PyTorch Dataset
│   ├── device.py               Automatic device selection (CUDA → MPS → CPU)
│   ├── missing_frames.py       Missing-frame simulation and mask generation
│   └── tracings.py             Area-based ED/ES tracing processing
├── scripts/
│   ├── check_environment.py    Environment and deep-learning compute verification
│   ├── inspect_dataset.py      Dataset statistics and integrity inspection
│   ├── test_dataloader.py      Dataloader batch loading smoke test
│   ├── validate_ed_es.py       ED/ES tracing consistency validation
│   ├── visualize_missing_frames.py  Missing-frame simulation visualization
│   └── visualize_samples.py    Sample video frame grid visualizer
└── tests/
    ├── test_dataset.py         Dataset loading and tensor shape tests
    ├── test_missing_frames.py  Missing-frame simulation, mask, and input tests
    ├── test_tracings.py        ED/ES tracing geometry and edge-case tests
    └── test_validation_logic.py  Validation script logic and error-handling tests
dynamic-master/               Authors' original EchoNet-Dynamic implementation
```

**Not tracked in Git** (excluded by `.gitignore`):

```
data/                   Dataset directory (FileList.csv, VolumeTracings.csv, Videos/)
*.avi, *.mp4            Echocardiography video files
*.zip                   Dataset archives (EchoNet-Dynamic.zip)
.venv/                  Python virtual environment
outputs/                Generated figures, visual grids, and CSV reports
checkpoints/            Training checkpoints; two final best weights use Git LFS
__pycache__/            Python bytecode caches (*.pyc)
.pytest_cache/          Pytest execution caches
```

## 6. Installation and Setup

### Prerequisites

- Python 3.11 (recommended; 3.10+ supported)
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

> **GPU users (CUDA):** The default `requirements.txt` specifies CPU-only PyTorch wheels. For NVIDIA GPU acceleration, install the appropriate CUDA build from [pytorch.org](https://pytorch.org/get-started/locally/) (e.g. `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124`).

### Dataset placement

Download EchoNet-Dynamic from [echonet.github.io/dynamic](https://echonet.github.io/dynamic/) and extract it into `data/raw/EchoNet-Dynamic`:

```
CS512Project/data/raw/EchoNet-Dynamic/
├── FileList.csv
├── VolumeTracings.csv
└── Videos/
    ├── 0X100009310A3BD7FC.avi
    └── ...
```

### Environment verification

```bash
python scripts/check_environment.py
```

A successful run verifies Python, PyTorch, tensor computations, gradient backpropagation, and optimizer updates, outputting `PASS: Environment is READY for deep learning`.

## 7. Running the Project

### Reproduce the complete-video EF baseline with the authors' implementation

On Apple Silicon, after activating a Python environment with the required packages, run `bash scripts/run_official_ef_mps.sh` from the project root. The script checks the three dataset inputs and MPS availability, then launches the authors' training and test command under `caffeinate` with batch size 4. Override `PYTHON_BIN`, `DATA_DIR`, `OUTPUT_DIR`, `EPOCHS`, `BATCH_SIZE`, `NUM_WORKERS`, or `TRAIN_PATIENTS` as environment variables if needed. Separate output directories are used for different training-set sizes and epoch counts so a later run cannot accidentally resume from a different experiment. Set `RUN_TEST=0` for a training pilot; the default runs the full validation and test evaluation after training.

The original EchoNet-Dynamic code must be placed in `dynamic-master/` after obtaining it from the upstream authors; it is intentionally not committed here. It expects a dataset directory containing **all three** of `FileList.csv`, `VolumeTracings.csv`, and `Videos/`. Its dataset loader checks the traced frames even for EF-only training. Place the dataset at the project root in `EchoNet-Dynamic/`; run from `dynamic-master/` in an environment with its dependencies installed:

```bash
cd dynamic-master
python -m echonet video \
  --data_dir ../EchoNet-Dynamic \
  --output ../outputs/official_ef \
  --model_name r2plus1d_18 \
  --frames 32 --period 2 \
  --pretrained --batch_size 4 --num_epochs 45 --device mps --run_test
```

The model is the paper's Kinetics-400 initialized R(2+1)D-18 clip-level EF regressor. The 4-video batch is a hardware adjustment for this 16 GB Mac; the paper used a larger batch. The authors' script trains on the dataset's TRAIN split, selects the lowest validation-loss checkpoint, and reports one-clip and all-clip validation/test results. `--run_test` is essential: without it, the official command trains but skips test evaluation. Results are written to `outputs/official_ef/`. The paper's separate segmentation and beat-by-beat aggregation stages are outside this first EF baseline run. The local copy of the official script has one compatibility adjustment to accept `--device mps`.

The copied `dynamic-master/requirements.txt` pins 2021 packages, including PyTorch 1.8, and is not a portable installation recipe for a current Python environment. Install a compatible PyTorch/Torchvision pair and the package's remaining dependencies for your platform; retain versions and command line in the final experiment report. A run without the actual dataset does not produce a valid reproduction result.

### Inspect the dataset

```bash
python scripts/inspect_dataset.py --data-dir data/raw/EchoNet-Dynamic
```

### Test the dataloader

```bash
python scripts/test_dataloader.py
```

### Validate ED/ES frame identification consistency

```bash
python scripts/validate_ed_es.py --data-dir data/raw/EchoNet-Dynamic --samples 100
```

### Visualize missing-frame simulation

```bash
# Windows PowerShell
$env:PYTHONPATH="."; python scripts/visualize_missing_frames.py --data-dir data/raw/EchoNet-Dynamic --missing-perc 25 --seed 42

# macOS / Linux
PYTHONPATH=. python scripts/visualize_missing_frames.py --data-dir data/raw/EchoNet-Dynamic --missing-perc 25 --seed 42
```

### Visualize sample video frames

```bash
python scripts/visualize_samples.py --data-dir data/raw/EchoNet-Dynamic --n-frames 12
```

### Check device selection

```bash
python src/device.py
```

## 8. Testing

Run the complete test suite:

```bash
python -m pytest tests/ -v
```

**Latest verified result: 33 passed, 0 failed, 0 skipped** (verified 2026-11-07).

### Test coverage

| Test file | Tests | What is covered |
|-----------|-------|-----------------|
| `tests/test_dataset.py` | 3 | Split filtering (`TRAIN`, `VAL`, `TEST`), output tensor shape `(C, T, H, W)` and `[0, 1]` range, short-video temporal padding |
| `tests/test_missing_frames.py` | 25 | 0% missing identity check, all-ones mask, exact missing counts at 10/25/50/75%, 100% missing zero-fill and all-zeros mask, mask-to-frame correspondence, random seed reproducibility, input tensor immutability, invalid input validation (non-tensor, 3D, 5D, zero temporal length, negative percentage, percentage > 100) |
| `tests/test_tracings.py` | 3 | Area-based ED/ES identification from polygon geometry, ambiguous area rejection (≤1% difference), handling of missing tracings |
| `tests/test_validation_logic.py` | 2 | End-to-end validation accuracy logic with known geometric inputs, single-frame skipping behavior and empty DataFrame schema stability |

## 9. Completed EF experiments

- Trained the official R(2+1)D-18 clip-level baseline on complete videos.
- Trained the 2-D encoder plus gap-aware temporal Mamba EF regressor in
  `src/mamba_ef.py` using the official TRAIN/VAL splits.
- Evaluated both models on the same official TEST clips and masks at 0%, 10%,
  25%, 50%, and 75% missing frames, with random and consecutive removal.
- Tested missing-frame positions using traced ED/ES frames. The exact-phase
  subset contains 261 eligible TEST clips, not the whole TEST split.
- Ran the paired phase-consistency fine-tuning ablation with `lambda=0` and
  `lambda=0.25`. It gave no clear overall gain; see
  [RESULTS.md](experiments/phase_consistency/RESULTS.md).

The complete and missing-frame comparison uses one clip-level EF prediction per
video. The extra phase-consistency experiment is reported separately and does
not replace the original Mamba model.

## 10. Reproducibility, Limitations, and Research Notes

### Random seeds
- `simulate_missing_frames()` accepts an explicit `seed` parameter for reproducible frame dropout.
- Clip extraction in this repository's `EchoNetDataset` relies on Python's `random` module for training-split start index selection. The authors' `dynamic-master/` code has its own loader and seed management.

### Current limitations
1. **Synthetic missingness only** — Main results remove frames using random or consecutive synthetic masks. Real clinical frame loss may involve other patterns and partial corruption.
2. **No learned imputation** — The main models estimate EF from the remaining frames; interpolation was evaluated only as a supplementary input mode.
3. **Geometric ED/ES heuristic** — Tracing-based ED/ES identification relies on centroid-angle sorting and shoelace area calculation. This assumes roughly star-shaped, convex cavity contours and is not an independent clinical gold standard.
4. **Single-center dataset** — The current pipeline is built on EchoNet-Dynamic (Stanford University). Generalization across vendors, imaging presets, and acoustic windows has not been evaluated.
5. **CPU-only defaults** — Pinned dependencies specify CPU wheels; GPU training requires configuring an environment with CUDA-enabled PyTorch.

## 11. License and Citation

### Project License
> **Notice:** No open-source or commercial license has been selected for this project yet. All rights are reserved by the authors. The code is shared on GitHub for research tracking and course assessment purposes. Do not redistribute or use in commercial applications without explicit permission.

### Dataset Citation
The EchoNet-Dynamic dataset is governed by the [EchoNet Data Use Agreement](https://echonet.github.io/dynamic/). When using the dataset, cite the original publication:

```bibtex
@article{ouyang2020video,
  title={Video-based AI for beat-to-beat assessment of cardiac function},
  author={Ouyang, David and He, Bryan and Ghorbani, Amirata and Yuan, Neal and Ebinger, Joseph and Langlotz, Curtis P and Heidenreich, Paul A and Harrington, Robert A and Liang, David H and Ashley, Euan A and Zou, James Y},
  journal={Nature},
  volume={580},
  number={7802},
  pages={252--256},
  year={2020},
  publisher={Nature Publishing Group}
}
```
