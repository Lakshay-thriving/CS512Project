# Missing-frame position on the official TEST set

Same 563 eligible TEST videos, one 32-frame clip per video. Every incomplete condition removes exactly eight frames (25%). Both models receive the same shortened clip in each condition.

| Condition | Baseline MAE | Mamba MAE | Baseline ΔMAE | Mamba ΔMAE | Baseline bias | Mamba bias |
|---|---:|---:|---:|---:|---:|---:|
| Complete | 4.109 | 4.837 | +0.000 | +0.000 | +0.283 | +0.007 |
| Random | 4.430 | 4.823 | +0.321 | -0.013 | -0.832 | +0.387 |
| Random block | 7.007 | 5.264 | +2.898 | +0.427 | -4.768 | -0.379 |
| Around ED | 5.188 | 4.908 | +1.079 | +0.071 | -2.822 | -0.338 |
| Around ES | 11.211 | 6.687 | +7.102 | +1.850 | -10.075 | -2.470 |
| Mid-systole | 8.199 | 5.069 | +4.090 | +0.233 | -6.734 | +0.796 |
| Post-ES diastole | 4.495 | 4.851 | +0.385 | +0.015 | -1.164 | +0.198 |

MAE and ΔMAE are EF percentage points. Bias is mean(predicted EF − reference EF); a negative value means underestimation. The mid-systole block stays strictly between traced ED and ES; the post-ES diastole block stays after ES. ED/ES were inferred from the two traced LV areas. Diastole is a proxy because the next ED is not annotated.

Near-phase subset: 563 of 1276 TEST videos. ES is exact; ED may be one original frame away. Clips that could not fit all four eight-frame blocks were excluded. Use the exact-phase subset for the strict assignment result.

This is a separate subset from the main 1,276-video missing-ratio evaluation.

![MAE by missing-frame position](position_mae.png)
