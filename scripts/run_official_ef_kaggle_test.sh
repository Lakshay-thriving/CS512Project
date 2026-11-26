#!/usr/bin/env bash
# Evaluate the best complete-video EF checkpoint with the official EchoNet code.
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON_BIN:-python3}"
data_dir="${DATA_DIR:?Set DATA_DIR to the EchoNet-Dynamic directory}"
best_weights="${BEST_WEIGHTS:?Set BEST_WEIGHTS to the finished run best.pt}"
output_dir="${OUTPUT_DIR:-/kaggle/working/echonet_ef_test}"
batch_size="${BATCH_SIZE:-8}"
workers="${NUM_WORKERS:-4}"

for required in "$data_dir/FileList.csv" "$data_dir/VolumeTracings.csv" "$data_dir/Videos" "$best_weights"; do
  [[ -e "$required" ]] || { echo "Missing $required" >&2; exit 1; }
done
if [[ -e "$output_dir/checkpoint.pt" ]]; then
  echo "Evaluation output must be a new directory without a training checkpoint: $output_dir" >&2
  exit 1
fi

"$python_bin" -u - "$best_weights" <<'PY'
import sys
import torch

assert torch.cuda.is_available(), "Enable a Kaggle GPU accelerator"
checkpoint = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
assert checkpoint["frames"] == 32 and checkpoint["period"] == 2
print("Evaluating best checkpoint from epoch {} (validation MSE {:.3f})".format(
    checkpoint["epoch"] + 1, checkpoint["loss"]), flush=True)
print("CUDA GPUs:", torch.cuda.device_count(), flush=True)
PY

mkdir -p "$output_dir"
cd "$repo_dir/dynamic-master"
export PYTHONUNBUFFERED=1
exec "$python_bin" -u -m echonet video \
  --data_dir "$data_dir" --output "$output_dir" \
  --model_name r2plus1d_18 --frames 32 --period 2 \
  --random --weights "$best_weights" --num_epochs 0 --run_test \
  --batch_size "$batch_size" --num_workers "$workers" --device cuda
