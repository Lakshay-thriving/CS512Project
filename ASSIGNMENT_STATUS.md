# Assignment 6: what this repository contains

This checklist follows `6.pdf`. It distinguishes completed experiments from
artifacts that are published in Git and from assignment targets not met.

| Assignment item | Current status | Repository evidence |
| --- | --- | --- |
| Official split; 32-frame clips sampled every second frame | Implemented | `scripts/train_mamba.py`, `scripts/evaluate_missing.py`, `paired_test/metrics.csv` |
| Complete-video R(2+1)D-18 baseline | Trained and evaluated; complete TEST MAE 4.264, close to the 4.22 clip reference | `scripts/run_official_ef_mps.sh`, `echonet_ef_full/best.pt` (Git LFS), `paired_test/metrics.csv` |
| 2-D encoder, temporal selective state-space model, EF head, gap-aware change | Implemented as a **Mamba-style pure-PyTorch model** with elapsed-time decay and a gap write gate; it is not the official fused `mamba-ssm` package | `src/mamba_ef.py`, `scripts/train_mamba.py`, `outputs/mamba_full/best.pt` (Git LFS) |
| Same test clips/masks and removal mode for both models | Implemented in the paired evaluation | `scripts/evaluate_missing.py`, `paired_test/metrics.csv` |
| Main TEST tables: MAE, MSE, RMSE, R², MAPE, Pearson, prediction shift, bias, ΔMAE and relative ΔMAE at 0/10/25/50/75%, random/block | Computed and published as aggregate results | `outputs/main_eval_original/main_eval_tables.md`, `paired_test/metrics.csv` |
| MAE-versus-missing-ratio plot and robustness AUC | Computed and published | `outputs/main_eval_original/mae_vs_missing_ratio.png`, `outputs/main_eval_original/robustness_auc.csv` |
| Position study around ED, ES, systole and post-ES diastole | Computed on an exact-phase **261-video TEST subset**, with the same masks for both models; not all TEST clips qualify | `outputs/position_test_exact/position_summary.md`, `outputs/position_test_exact/metrics.csv` |
| Four input-handling methods | Tested at 25% missing without retraining; supplementary to the main removal comparison | `outputs/input_modes_test/input_modes_summary.md`, `outputs/input_modes_test/metrics.csv` |
| MC-dropout uncertainty | Computed for Mamba; baseline's trained architecture has no dropout, so an equivalent baseline MC-dropout result is unavailable | `outputs/uncertainty_test_full/summary.md` |
| Efficiency | Parameter counts, logged training hours and Apple MPS network inference times measured; the recorded MPS allocation is **not CUDA peak memory** | `outputs/efficiency/metrics.csv` |
| Additional metrics beyond the prescribed list | 90th-percentile absolute error and Bland–Altman agreement limits computed | `outputs/main_eval_original/additional_metrics.md` |
| Student novelty ablation | Phase-consistency loss tested against a matched zero-loss control; **no clear overall benefit** | `experiments/phase_consistency/RESULTS.md` |

## Important limits

- The assignment expects the proposed model to be no worse than the baseline
  on complete clips. This target was **not met**: original Mamba MAE was 4.926
  versus baseline MAE 4.264 on the full TEST set.
- The assignment says traced ED/ES frame numbers are for position experiments.
  The separate phase-consistency **extra experiment** used TRAIN tracings in its
  loss. It must not be presented as the assignment's original proposed model.
  The main Mamba comparison did not use traced ED/ES labels for its EF loss.
- A baseline MC-dropout result and CUDA peak-memory result are not available.
  The hardware used for baseline and Mamba training also differed, so their
  logged training hours are not a controlled speed comparison.
- A final written report with the additional-literature discussion has been
  deferred at the user's request. Tables and figures are published here, but
  this repository is not itself the finished report.
- The phase-consistency raw comparison and its exact bootstrap interval
  endpoints are still on the GPU server. `RESULTS.md` contains the supplied
  summary and notes that both reported intervals include zero.
- The EchoNet dataset, including videos and its per-video labels/tracings,
  is not published here. Per-video predictions and masks containing dataset
  identifiers are also omitted. The upstream EchoNet implementation must be
  obtained separately from its authors. Aggregate results and selected model
  aggregate results and the two original best weights are the shareable
  artifacts in this repository. The best weights use Git LFS.
