# Input-handling study

Official TEST set: 1276 paired videos, 25% of the 32 sampled frames missing. The two models use the same source clip and missing-frame mask for each row.

| Missing pattern | Input method | Baseline MAE | Mamba MAE | Baseline shift | Mamba shift |
|---|---|---:|---:|---:|---:|
| Random | Removal | 4.590 | 4.967 | 2.061 | 0.684 |
| Random | Zero fill | 5.038 | 5.118 | 2.918 | 1.219 |
| Random | Repeat | 4.661 | 4.968 | 2.112 | 0.635 |
| Random | Interpolation | 4.594 | 4.936 | 1.994 | 0.515 |
| Block | Removal | 5.976 | 5.072 | 4.215 | 1.066 |
| Block | Zero fill | 5.639 | 5.131 | 3.702 | 1.219 |
| Block | Repeat | 5.708 | 5.227 | 3.615 | 1.498 |
| Block | Interpolation | 5.706 | 5.136 | 3.695 | 1.278 |

MAE and prediction shift are in EF percentage points. Removal is the pre-registered main comparison. The other methods are a test-time input-handling study using the same trained checkpoints; neither model was retrained for the filled inputs. For Mamba, filled frames are treated as observed at consecutive times, because they occupy all 32 positions.

![MAE by input-handling method](input_modes_mae.png)
