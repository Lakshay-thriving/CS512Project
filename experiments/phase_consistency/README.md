# Phase aware paired consistency for EF

**Outcome:** The matched control and TEST evaluation are complete. The extra
loss gave no clear overall benefit; see [RESULTS.md](RESULTS.md). The original
Mamba remains the main proposed model.

This experiment adds one training rule to the existing `MambaEF`. It does not
change `src/mamba_ef.py` or any baseline outputs.

For every official TRAIN video, sample one 32-frame clip at stride 2. Make a
complete view and a second view with random or consecutive missing frames at
10%, 25%, 50%, or 75%. Both views have the same true EF label. The model is
supervised on both. A small extra loss encourages the incomplete prediction to
match the complete prediction from that same clip. The complete prediction is
detached in this extra loss. If the missing mask hides a traced ED/ES frame (or
the closest sampled frame, at most one raw frame away), the extra consistency
loss is set to zero for that clip; both supervised EF losses still apply.

The ED/ES labels are inferred from the two TRAIN tracings by LV area, following
the existing position evaluation. A tracing belongs to one cardiac cycle. If
neither traced phase falls inside a sampled clip, the method cannot detect a
critical gap there, so the consistency weight remains one. This limitation
must be stated when discussing the experiment. VAL annotations are not used by
the loss; TEST is untouched until the final comparison.

Loss per clip:

`0.5 * MSE(EF_complete, true_EF) + 0.5 * MSE(EF_missing, true_EF)`

`+ lambda * visible_phase_weight * MSE(EF_missing, stopgrad(EF_complete))`

`visible_phase_weight` is zero when the known ED or ES sample was removed and
one otherwise. `lambda` defaults to 0.25. Both views use the same video clip,
so the extra loss compares paired inputs. This differs from the earlier Mamba
trainer, which sampled one view per video per step and had no paired loss.

## Server use

Place the folder directly at `gpu_atari_run/phase_consistency/`. The folder is
self-contained when transferred with `rsync -aL`: it includes
`EchoNet-Dynamic/` (all videos, labels, and tracings), `dynamic-master/`,
`src/`, `scripts/`, and the original baseline and Mamba `best.pt` weights.
Locally, those large inputs are links to the existing copies to avoid using
another 7.8 GB of Mac disk space. **The transfer must use `-L`** to copy their
contents into real directories/files on the server.
After a fresh Git clone, run `bash experiments/phase_consistency/prepare_bundle.sh`
from the project root after putting the dataset and original best checkpoints
in their documented local locations, and after obtaining the upstream EchoNet
source in `dynamic-master/`. The script creates those links; Git does not store
the videos or upstream source. The original baseline and Mamba `best.pt` files
are tracked with Git LFS; phase-consistency run checkpoints remain on the
server. The upstream repository's bundled license notice restricts
redistribution.

Create and activate a Python 3.11 Conda environment, then install the runtime
dependencies from inside the transferred folder:

```bash
conda create -n phase_consistency python=3.11 -y
conda activate phase_consistency
cd ~/gpu_atari_run/phase_consistency
bash install.sh
```

`install.sh` checks the NVIDIA driver, installs the matching official CUDA
PyTorch 2.5.1 wheel (CUDA 12.1 or 11.8), installs the other Python packages,
and runs a small GPU operation plus EchoNet import. It deliberately does not
install the root project's old `requirements.txt`, which pins CPU-only torch.

From **inside `phase_consistency/`**, in a CUDA-enabled Python environment:

```bash
mkdir -p outputs/phase_consistency
bash run.sh 2>&1 | tee outputs/phase_consistency/console.log
```

The launcher fine-tunes the bundled original Mamba `best.pt`, avoiding an
ImageNet download. The trainer saves `latest.pt` after every epoch and `best.pt` when the mean of
complete and mixed-missing VAL MSE improves. The same command resumes after an
interruption. Never launch a second copy while the first is still running.

For a fair loss ablation, run a second job with the same seed, dataset, model,
and paired supervised views, but with the new penalty disabled:

```bash
OUTPUT_DIR=outputs/phase_consistency_control CONSISTENCY_WEIGHT=0 \
  bash run.sh \
  2>&1 | tee outputs/phase_consistency_control.log
```

Use separate output directories. The older Mamba remains the historical
baseline; this control isolates the effect of the new loss.

After training, the existing paired TEST evaluator can read the new `best.pt`
without model changes:

```bash
python scripts/evaluate_missing.py \
  --mamba outputs/phase_consistency/best.pt \
  --output outputs/phase_consistency_test
python scripts/evaluate_positions.py \
  --mamba outputs/phase_consistency/best.pt \
  --output outputs/phase_consistency_positions
```

The saved comparison against a matched `CONSISTENCY_WEIGHT=0` run is summarized
in [RESULTS.md](RESULTS.md). Keep the two 20-epoch fine-tuning runs separate
from the original Mamba checkpoint and from the full 1,276-video TEST results.

The input mode is still removal inside `MambaEF`: missing frames are excluded
before encoding, and elapsed original clip positions are supplied to the SSM.
The code uses the official TRAIN and VAL splits. Do not choose the model or
`lambda` from TEST results.
