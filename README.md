# Cardiac Function Prediction from Echocardiography Videos with Missing Frames

**Subject:** AI-512

**Team Number:** 9

## Project description

This project predicts left ventricular ejection fraction (EF) from echocardiography videos when some frames are missing. We first trained a video model on complete clips and measured how its predictions changed when frames were removed. We then trained a temporal Mamba-style model that uses the gaps between the remaining frames. Both models were tested on the same clips and missing-frame patterns.

The main finding has a trade-off: the R(2+1)D-18 baseline is more accurate on complete clips, while our model loses less accuracy as more frames disappear. Missing frames here are **synthetically removed** from complete videos. We have not tested real acquisition failures.

## Results at a glance

The main comparison uses the official EchoNet-Dynamic TEST split: 1,276 videos, one 32-frame clip per video, sampled every second frame. Missing frames are removed, leaving a shorter clip for both models. MAE is mean absolute error in EF percentage points; lower is better.

| Frames removed | Baseline, random | Mamba-style, random | Baseline, consecutive | Mamba-style, consecutive |
| --- | ---: | ---: | ---: | ---: |
| 0% | 4.264 | 4.926 | 4.264 | 4.926 |
| 25% | 4.592 | 4.967 | 5.978 | 5.071 |
| 50% | 6.633 | 5.068 | 7.636 | 5.712 |
| 75% | 9.495 | 5.504 | 9.511 | 6.096 |

The baseline is better by 0.662 EF points on complete clips, so we did **not** meet the brief's target of matching it when no frames are missing. At 75% missing frames, the Mamba-style model has the lower error for both patterns. The [full metrics](paired_test/metrics.csv) include the 10% condition and the other measures. The [main results tables and plot](outputs/main_eval_original/main_eval_tables.md) are easier to read.

Our model is a **pure PyTorch Mamba-style implementation**, with state updates that account for the time between observed frames. It does not use the official `mamba-ssm` fused kernels. A later phase-consistency experiment did not show a clear overall improvement, so the original model remains the one in the table above. See the [phase-consistency results](experiments/phase_consistency/RESULTS.md).

## What is in the repo

- `src/mamba_ef.py` and `src/missing_frames.py`: the temporal model and missing-frame masks.
- `scripts/train_mamba.py` and `scripts/evaluate_missing.py`: training and the paired TEST evaluation.
- `scripts/run_official_ef_mps.sh`: a launcher for the original baseline on Apple Silicon.
- `paired_test/metrics.csv` and `outputs/`: aggregate results, figures, and experiment settings.
- `echonet_ef_full/best.pt` and `outputs/mamba_full/best.pt`: the selected weights, stored with Git LFS.
- `echonet_ef_full/checkpoint.pt` and `outputs/mamba_full/latest.pt`: final resumable training checkpoints, also stored with Git LFS.
- `Dockerfile` and `DEPLOYMENT.md`: a CPU container and steps for running the saved models on an approved input video.
- `report/report.tex` and `Team9_Report.pdf`: editable report source and final report.
- `tests/`: checks for dataset loading, masks, and tracing logic.

The [assignment status](ASSIGNMENT_STATUS.md) lists completed work and open limits. The [additional evaluation notes](scripts/README_additional_eval.md) cover frame position, input handling, uncertainty, and efficiency.

## Getting set up

You need Python, Git LFS, and the [EchoNet-Dynamic dataset](https://echonet.github.io/dynamic/). The dataset is not included here; get it from the dataset owners under their data use terms. Training and evaluation also import the [authors' EchoNet code](https://github.com/echonet/dynamic), which should be placed in `dynamic-master/` at the project root.

The main scripts expect this layout:

```text
CS512Project/
├── EchoNet-Dynamic/
│   ├── FileList.csv
│   ├── VolumeTracings.csv
│   └── Videos/
├── dynamic-master/
├── echonet_ef_full/best.pt
└── outputs/mamba_full/best.pt
```

Clone with Git LFS installed so the `.pt` files download as weights rather than pointer files:

```bash
git lfs install
git clone https://github.com/Lakshay-thriving/CS512Project.git
cd CS512Project
git lfs pull
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`requirements.txt` lists the versions used in the local Python 3.10 environment. For CUDA, install a compatible PyTorch and Torchvision pair for your GPU. The upstream EchoNet code is needed for the baseline and paired evaluation. Its older pinned requirements may need adjustment for a current Python version.

For a single-video demo using the saved models, including a Docker option, see [DEPLOYMENT.md](DEPLOYMENT.md).

### Run the saved-model comparison

Once the dataset, upstream code, and weights are in place, run from the project root:

```bash
python scripts/evaluate_missing.py --data EchoNet-Dynamic --device cpu --output outputs/my_paired_test
```

Use `--device cuda` or `--device mps` if your PyTorch installation supports it. The script writes aggregate metrics plus per-video predictions and masks to the output folder. The per-video files contain dataset identifiers; keep them private. The published aggregate numbers are in `paired_test/metrics.csv`.

### Train the models

For the original R(2+1)D-18 baseline on an Apple Silicon Mac:

```bash
bash scripts/run_official_ef_mps.sh
```

For the gap-aware model with a CUDA-enabled PyTorch installation:

```bash
python scripts/train_mamba.py --data EchoNet-Dynamic --device cuda --output outputs/my_mamba_run
```

Both runs take much longer than a setup check. The baseline launcher accepts `DATA_DIR`, `OUTPUT_DIR`, `EPOCHS`, and `BATCH_SIZE` as environment variables. The Mamba training script accepts `--epochs`, `--batch-size`, and other options shown by `--help`. If you train a new checkpoint, pass its path with `--mamba` for the paired evaluation.

To run the local checks:

```bash
python -m pytest tests/ -q
```

## Limits and credits

This is a single-dataset study using one clip per TEST video. Random and consecutive frame removal are controlled simulations; they do not cover every kind of real video corruption. The ED/ES position analysis uses a smaller 261-video subset, so those numbers should not be mixed with the full TEST results. The phase-consistency trial is a separate ablation.

The dataset and baseline implementation come from [Ouyang et al., *Nature* (2020)](https://doi.org/10.1038/s41586-020-2145-8) and the [EchoNet-Dynamic project](https://echonet.github.io/dynamic/). No license has been added to this repository; contact the authors before reusing its code or weights.
