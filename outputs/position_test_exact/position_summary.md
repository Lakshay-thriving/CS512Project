# Missing-frame position on the official TEST set

Same 261 eligible TEST videos, one 32-frame clip per video. Every incomplete condition removes exactly eight frames (25%). Both models receive the same shortened clip in each condition.

| Condition | Baseline MAE | Mamba MAE | Baseline ΔMAE | Mamba ΔMAE | Baseline bias | Mamba bias |
|---|---:|---:|---:|---:|---:|---:|
| Complete | 4.092 | 4.980 | +0.000 | +0.000 | +0.166 | -0.487 |
| Random | 4.392 | 4.938 | +0.300 | -0.042 | -0.923 | -0.024 |
| Random block | 6.718 | 5.291 | +2.626 | +0.311 | -4.709 | -0.862 |
| Around ED | 5.353 | 5.031 | +1.261 | +0.052 | -3.143 | -0.802 |
| Around ES | 11.161 | 7.153 | +7.069 | +2.173 | -9.997 | -3.099 |
| Mid-systole | 8.542 | 5.096 | +4.450 | +0.116 | -7.249 | +0.386 |
| Post-ES diastole | 4.446 | 4.952 | +0.354 | -0.028 | -1.317 | -0.380 |

MAE and ΔMAE are EF percentage points. Bias is mean(predicted EF − reference EF); a negative value means underestimation. The mid-systole block stays strictly between traced ED and ES; the post-ES diastole block stays after ES. ED/ES were inferred from the two traced LV areas. Diastole is a proxy because the next ED is not annotated.

Exact-phase subset: 261 of the 563 phase-eligible TEST videos. Both traced ED and ES frames are exactly present in the sampled stride-2 clip. The other phase-eligible clips have an ED sample one original frame away; their results are kept separately as a near-phase sensitivity analysis.

This is a separate subset from the main 1,276-video missing-ratio evaluation.

![MAE by missing-frame position](position_mae.png)
