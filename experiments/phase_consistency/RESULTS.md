# Phase-consistency ablation results

The aim was to test whether an extra, phase-aware paired consistency loss helps
the missing-frame Mamba EF model. Both runs began from the same original Mamba
checkpoint, used paired complete/missing views, and differed only in the extra
loss weight: control `lambda=0` versus phase consistency `lambda=0.25`.

## Full official TEST set

The phase-consistency model was evaluated on **1,276 videos**, with one
32-frame, stride-2 clip per video and the same frame-removal protocol as the
earlier paired test. These values were supplied from the completed server run.

| Condition | MAE (EF points) |
| --- | ---: |
| Complete | 5.06 |
| Random missing 10% | 5.07 |
| Random missing 25% | 5.08 |
| Random missing 50% | 5.19 |
| Random missing 75% | 5.60 |
| Consecutive gap 10% | 5.10 |
| Consecutive gap 25% | 5.14 |
| Consecutive gap 50% | 5.84 |
| Consecutive gap 75% | 6.25 |

Complete-video RMSE was **6.96 EF points** and R² was **0.676**. The 75%
consecutive gap increased MAE by **1.19 points** relative to complete clips.
The original Mamba's complete MAE was **4.93** and its 75% consecutive-gap MAE
was **6.10** under the earlier paired test. Thus the new run did not improve
those headline results. The original values are in the repository's
`paired_test/metrics.csv` when that artifact is present.

## ED/ES position test and matched control

This is a **261-video subset of TEST**, restricted to clips where the traced ED
and ES frames were both sampled exactly. The two trained variants saw identical
clips and missing masks. Lower MAE is better.

| Condition | Control `lambda=0` | Phase consistency `lambda=0.25` | Change |
| --- | ---: | ---: | ---: |
| Complete clip | 5.048 | 5.083 | +0.035 |
| Gap over ED | 5.111 | 5.225 | +0.114 |
| Gap over ES | 6.962 | 6.786 | −0.176 |

Paired 95% bootstrap intervals **included zero** for both ED and ES gap
effects. The exact interval endpoints were not included in the summary supplied
to this local repo; they should be read from the server's saved comparison.
Combined validation MSE was **45.38 for the control** and **47.35 for phase
consistency**. Both runs stopped after epoch 20 and selected epoch 9.

**Conclusion:** The new loss showed no clear overall benefit. The lower ES-gap
MAE is only a trend; the paired interval includes zero, while ED-gap and
complete-clip MAE were higher. The original Mamba remains the main proposed
model. Report this as an additional ablation, not as an improvement claim.

## Provenance and reproducibility

The numeric results above are transcribed from the user's completed server
runs on 2026-11-26. The raw server files have not yet been imported into this
Mac workspace. Their reported locations are:

- `~/gpu_atari_run/phase_consistency/outputs/phase_consistency_test/metrics.csv`
- `~/gpu_atari_run/phase_consistency/outputs/phase_consistency_control_edes/comparison.txt`

The training and evaluation commands are in `README.md` beside this file.
Keep the complete TEST set and the exact-phase 261-video subset separate when
presenting numbers.
