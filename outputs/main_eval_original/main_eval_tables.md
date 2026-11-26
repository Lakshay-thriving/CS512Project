# Main EF evaluation — original models

Official EchoNet-Dynamic TEST set, n = 1276 videos. One fixed 32-frame, stride-2 clip per video; the same removed frames are used for both models. MAE, RMSE, and ΔMAE are EF percentage points.

## Random missing frames

| Model | Metric | 0% (complete) | 10% | 25% | 50% | 75% |
|---|---|---:|---:|---:|---:|---:|
| R(2+1)D-18 baseline | MAE (EF points) | 4.264 | 4.408 | 4.592 | 6.633 | 9.495 |
| R(2+1)D-18 baseline | MSE (EF points²) | 31.458 | 33.651 | 36.363 | 68.066 | 130.079 |
| R(2+1)D-18 baseline | RMSE (EF points) | 5.609 | 5.801 | 6.030 | 8.250 | 11.405 |
| R(2+1)D-18 baseline | R² | 0.790 | 0.775 | 0.757 | 0.545 | 0.130 |
| R(2+1)D-18 baseline | MAPE (%) | 9.041 | 9.429 | 9.716 | 14.148 | 21.493 |
| R(2+1)D-18 baseline | Pearson r | 0.891 | 0.887 | 0.872 | 0.778 | 0.531 |
| R(2+1)D-18 baseline | Prediction shift (EF points) | 0.000 | 1.037 | 2.062 | 5.492 | 9.206 |
| R(2+1)D-18 baseline | Signed bias (EF points) | 0.696 | 1.190 | -0.632 | -2.950 | -3.735 |
| R(2+1)D-18 baseline | ΔMAE (EF points) | 0.000 | 0.144 | 0.328 | 2.369 | 5.231 |
| R(2+1)D-18 baseline | Relative ΔMAE | 0.000 | 0.034 | 0.077 | 0.555 | 1.227 |
| Mamba-style model | MAE (EF points) | 4.926 | 4.956 | 4.967 | 5.068 | 5.504 |
| Mamba-style model | MSE (EF points²) | 45.388 | 45.957 | 46.907 | 49.509 | 59.872 |
| Mamba-style model | RMSE (EF points) | 6.737 | 6.779 | 6.849 | 7.036 | 7.738 |
| Mamba-style model | R² | 0.696 | 0.693 | 0.686 | 0.669 | 0.600 |
| Mamba-style model | MAPE (%) | 10.885 | 11.002 | 11.099 | 11.544 | 12.670 |
| Mamba-style model | Pearson r | 0.836 | 0.835 | 0.832 | 0.824 | 0.781 |
| Mamba-style model | Prediction shift (EF points) | 0.000 | 0.342 | 0.684 | 1.250 | 2.221 |
| Mamba-style model | Signed bias (EF points) | 0.587 | 0.747 | 0.925 | 1.234 | 1.259 |
| Mamba-style model | ΔMAE (EF points) | 0.000 | 0.029 | 0.041 | 0.142 | 0.578 |
| Mamba-style model | Relative ΔMAE | 0.000 | 0.006 | 0.008 | 0.029 | 0.117 |

## Block missing frames

| Model | Metric | 0% (complete) | 10% | 25% | 50% | 75% |
|---|---|---:|---:|---:|---:|---:|
| R(2+1)D-18 baseline | MAE (EF points) | 4.264 | 4.420 | 5.978 | 7.636 | 9.511 |
| R(2+1)D-18 baseline | MSE (EF points²) | 31.458 | 34.360 | 60.678 | 93.799 | 129.925 |
| R(2+1)D-18 baseline | RMSE (EF points) | 5.609 | 5.862 | 7.790 | 9.685 | 11.398 |
| R(2+1)D-18 baseline | R² | 0.790 | 0.770 | 0.594 | 0.373 | 0.131 |
| R(2+1)D-18 baseline | MAPE (%) | 9.041 | 9.431 | 11.879 | 15.808 | 21.411 |
| R(2+1)D-18 baseline | Pearson r | 0.891 | 0.882 | 0.814 | 0.700 | 0.540 |
| R(2+1)D-18 baseline | Prediction shift (EF points) | 0.000 | 1.139 | 4.215 | 6.685 | 9.217 |
| R(2+1)D-18 baseline | Signed bias (EF points) | 0.696 | 0.767 | -2.968 | -4.160 | -3.955 |
| R(2+1)D-18 baseline | ΔMAE (EF points) | 0.000 | 0.156 | 1.714 | 3.372 | 5.247 |
| R(2+1)D-18 baseline | Relative ΔMAE | 0.000 | 0.037 | 0.402 | 0.791 | 1.231 |
| Mamba-style model | MAE (EF points) | 4.926 | 4.945 | 5.071 | 5.712 | 6.096 |
| Mamba-style model | MSE (EF points²) | 45.388 | 45.677 | 48.663 | 63.049 | 70.812 |
| Mamba-style model | RMSE (EF points) | 6.737 | 6.758 | 6.976 | 7.940 | 8.415 |
| Mamba-style model | R² | 0.696 | 0.695 | 0.675 | 0.578 | 0.526 |
| Mamba-style model | MAPE (%) | 10.885 | 10.958 | 11.252 | 12.551 | 13.562 |
| Mamba-style model | Pearson r | 0.836 | 0.836 | 0.823 | 0.766 | 0.731 |
| Mamba-style model | Prediction shift (EF points) | 0.000 | 0.410 | 1.065 | 2.224 | 3.175 |
| Mamba-style model | Signed bias (EF points) | 0.587 | 0.710 | 0.537 | -0.098 | 0.086 |
| Mamba-style model | ΔMAE (EF points) | 0.000 | 0.018 | 0.144 | 0.786 | 1.169 |
| Mamba-style model | Relative ΔMAE | 0.000 | 0.004 | 0.029 | 0.159 | 0.237 |

ΔMAE = MAE at the missing ratio − MAE at 0%; relative ΔMAE = ΔMAE / MAE at 0%.

![MAE versus missing ratio](mae_vs_missing_ratio.png)

## Robustness AUC

Trapezoidal area under MAE versus actual missing fraction from 0 to 0.75. The nominal 10% condition removes 3/32 frames (9.375%). Lower is better. Dividing the AUC by 0.75 gives the average MAE over this range.

| Model | Pattern | AUC | Average MAE across ratio range |
|---|---|---:|---:|
| R(2+1)D-18 baseline | random | 4.529 | 6.038 |
| R(2+1)D-18 baseline | block | 5.065 | 6.753 |
| Mamba-style model | random | 3.814 | 5.086 |
| Mamba-style model | block | 4.069 | 5.425 |
