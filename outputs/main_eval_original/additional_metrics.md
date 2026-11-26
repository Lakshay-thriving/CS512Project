# Additional EF evaluation metrics

The main tables already include MAE, MSE, RMSE, R², MAPE, Pearson correlation,
prediction shift, signed bias, and the absolute and relative MAE drop. The
robustness AUC uses trapezoidal integration of MAE from 0% to 75% missing frames.
The nominal 10% condition actually removes 3/32 frames (9.375%), and the AUC
uses that actual fraction. The *normalised AUC* divides by 0.75, so it reads as an average MAE across that
range. Lower is better.

| Model | Pattern | AUC (EF points × missing fraction) | Normalised AUC (EF points) |
|---|---|---:|---:|
| R(2+1)D-18 | Random | 4.529 | 6.038 |
| Mamba-style | Random | **3.814** | **5.086** |
| R(2+1)D-18 | Block | 5.065 | 6.753 |
| Mamba-style | Block | **4.069** | **5.425** |

We also added two measures of individual prediction errors. The **90th-percentile
absolute error** shows how large an error is among the worst 10% of videos.
**Bland–Altman limits of agreement** are the mean signed error ± 1.96 times its
standard deviation. They show the spread and direction of errors that an average
such as MAE can hide. These are descriptive limits; we do not claim clinical
interchangeability.

| Model | Condition | 90th-percentile absolute error | Lower limit | Upper limit |
|---|---|---:|---:|---:|
| R(2+1)D-18 | Complete | 9.11 | -10.22 | 11.61 |
| Mamba-style | Complete | 11.10 | -12.57 | 13.75 |
| R(2+1)D-18 | Random, 75% missing | 17.53 | -24.86 | 17.39 |
| Mamba-style | Random, 75% missing | 12.79 | -13.71 | 16.23 |
| R(2+1)D-18 | Block, 75% missing | 17.38 | -24.92 | 17.01 |
| Mamba-style | Block, 75% missing | 13.87 | -16.41 | 16.59 |

All rows use the same 1,276 official TEST videos. Full values for every condition
are in `robustness_auc.csv` and `agreement_metrics.csv` in this folder.

Additional literature: Bland, J. M. and Altman, D. G., “Statistical methods for
assessing agreement between two methods of clinical measurement,” *The Lancet*,
1986, doi:10.1016/S0140-6736(86)90837-8.
