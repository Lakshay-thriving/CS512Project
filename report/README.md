# CS512 final report

`report.tex` is the editable IEEE conference report. Compile from this folder with:

```sh
tectonic report.tex
```

The figure PNGs in `figures/` are copies of the saved aggregate plots under
`outputs/`. The TikZ figures in the source explain the masking process and model.
The paper uses the saved test results; it does not claim a fresh model run.
`inference_memory.csv` records the RTX A5000 benchmark values supplied by the
project team: one complete FP32 32-frame, 112 x 112 clip, 5 warmups and 30
inference passes per checkpoint. These are inference peaks, not training peaks.
`phase_training_memory.csv` records the separate RTX A5000 training benchmark
supplied by the project team. It measures phase-consistency training only; no
matching training-memory benchmark is available for the baseline or original
Mamba checkpoint.
