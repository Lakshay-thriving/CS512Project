# Prediction uncertainty from MC dropout

We tested the original Mamba-style model on all 1,276 official TEST videos.
For each video and condition, we kept its trained 20% regression-head dropout
active for 30 predictions and measured the standard deviation of the 30 EF
values. The encoder and temporal blocks stayed in evaluation mode. The same
fixed clips and missing-frame masks from the main paired test were used.

| Missing pattern | Missing ratio | Mean prediction SD (EF points) |
|---|---:|---:|
| Complete | 0% | 0.622 |
| Random | 10% | 0.617 |
| Random | 25% | 0.616 |
| Random | 50% | 0.604 |
| Random | 75% | 0.617 |
| Consecutive block | 10% | 0.617 |
| Consecutive block | 25% | 0.620 |
| Consecutive block | 50% | 0.646 |
| Consecutive block | 75% | 0.661 |

The spread is nearly flat for random missing frames. It rises modestly for
larger consecutive blocks. This is a measure of variation under dropout, not
a validated confidence interval for an individual EF estimate. The trained
R(2+1)D-18 baseline has no dropout layer, so the same MC-dropout procedure is
not available for it without changing the model.

![MC-dropout spread versus missing ratio](mc_spread.png)
