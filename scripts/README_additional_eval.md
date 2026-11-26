# Remaining evaluation runs

These scripts use the **original** trained checkpoints. The main comparison
continues to use frame removal for both models.

## 1. Position of the missing block

```bash
python -u scripts/evaluate_positions.py --device cuda --output outputs/position_test
python scripts/report_positions.py --results outputs/position_test
python scripts/filter_exact_positions.py \
  --source outputs/position_test --output outputs/position_test_exact
python scripts/report_positions.py --results outputs/position_test_exact
```

This removes eight of 32 frames. It selects only TEST videos for which one
32-frame, stride-2 clip can contain the traced ED and ES frames, an eight-frame
block strictly between them, and another eight-frame block after ES. All
conditions use the same eligible videos. `selection.csv` records every clip
start and traced frame, and `masks.jsonl` records every removal pattern. With
stride 2, some clips can contain ES exactly but only a frame one raw frame away
from ED. Use `position_test_exact` as the strict result containing both traced
frames exactly; keep the larger near-phase set as a sensitivity check. The
post-ES block is a diastole proxy: the next ED is not annotated.

## 2. Input handling

```bash
python -u scripts/evaluate_input_modes.py --device cuda \
  --paired-masks paired_test/masks.jsonl --ratio 0.25 \
  --output outputs/input_modes_test
python scripts/report_input_modes.py --results outputs/input_modes_test
```

The same saved 25% random/block masks and TEST clips are evaluated with removal,
zero filling, repetition, and interpolation. Both models receive each mode;
neither is retrained. This is a supplementary test-time comparison, and its
results must be labelled accordingly.

## 3. Prediction uncertainty

```bash
python -u scripts/evaluate_uncertainty.py --device cuda \
  --videos 1276 --passes 30 --output outputs/uncertainty_test_full
python scripts/report_uncertainty.py --results outputs/uncertainty_test_full
```

Only the trained Mamba-style model has a dropout layer. The script keeps its
encoder and state-space blocks in evaluation mode, then repeats the trained
regression head with dropout active. The R(2+1)D-18 baseline has no dropout,
so MC-dropout uncertainty is unavailable for that model without changing its
trained architecture.

## 4. Efficiency and extra metrics

```bash
python -u scripts/measure_efficiency.py --device cuda --output outputs/efficiency
python scripts/report_agreement.py \
  --predictions paired_test/predictions.csv \
  --output outputs/main_eval_original/agreement_metrics.csv
```

CUDA reports peak allocated GPU memory. On Apple MPS, the script reports the
current allocation after inference (and the driver allocation separately),
which is **not** a peak measurement. Inference
time is for one complete 32-frame clip at batch size one. Training hours are
the sum of recorded epoch training and validation time; the baseline's run
spanned Mac and Kaggle hardware, so its training hours should not be interpreted
as a controlled speed comparison with the institute GPU Mamba run.
