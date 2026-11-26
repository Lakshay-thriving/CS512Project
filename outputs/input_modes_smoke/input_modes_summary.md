# Input-handling study

Official TEST set: 3 paired videos, 25% of the 32 sampled frames missing. The two models use the same source clip and missing-frame mask for each row.

| Missing pattern | Input method | Baseline MAE | Mamba MAE | Baseline shift | Mamba shift |
|---|---|---:|---:|---:|---:|
| Random | Removal | 3.470 | 6.688 | 0.922 | 1.704 |
| Random | Zero fill | 1.049 | 4.106 | 3.343 | 5.783 |
| Random | Repeat | 3.318 | 8.068 | 1.093 | 0.537 |
| Random | Interpolation | 3.807 | 7.640 | 0.596 | 0.270 |
| Block | Removal | 6.879 | 3.541 | 6.578 | 4.420 |
| Block | Zero fill | 5.698 | 4.029 | 4.497 | 4.032 |
| Block | Repeat | 5.238 | 6.084 | 4.937 | 2.710 |
| Block | Interpolation | 3.777 | 6.512 | 4.491 | 2.012 |

MAE and prediction shift are in EF percentage points. Removal is the pre-registered main comparison. The other methods are a test-time input-handling study using the same trained checkpoints; neither model was retrained for the filled inputs. For Mamba, filled frames are treated as observed at consecutive times, because they occupy all 32 positions.

![MAE by input-handling method](input_modes_mae.png)
