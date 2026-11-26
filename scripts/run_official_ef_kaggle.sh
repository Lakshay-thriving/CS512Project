#!/usr/bin/env bash
# Continue the official EchoNet EF baseline from a full optimizer checkpoint.
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON_BIN:-python3}"
data_dir="${DATA_DIR:?Set DATA_DIR to the uploaded EchoNet-Dynamic directory}"
output_dir="${OUTPUT_DIR:-/kaggle/working/echonet_ef_full}"
epochs="${EPOCHS:-45}"
workers="${NUM_WORKERS:-4}"
max_hours="${MAX_HOURS:-10}"
patience="${EARLY_STOP_PATIENCE:-8}"
min_epochs="${MIN_EPOCHS:-20}"

if [[ ! -f "$output_dir/checkpoint.pt" ]]; then
  echo "Missing $output_dir/checkpoint.pt; upload/copy the saved checkpoint first." >&2
  exit 1
fi
if [[ -f "$output_dir/training_done.txt" ]]; then
  cat "$output_dir/training_done.txt"
  echo "Training is already complete; remove training_done.txt only if you intend to train further."
  exit 0
fi
for required in "$data_dir/FileList.csv" "$data_dir/VolumeTracings.csv" "$data_dir/Videos"; do
  [[ -e "$required" ]] || { echo "Missing $required" >&2; exit 1; }
done

gpu_count="$("$python_bin" -c 'import torch; print(torch.cuda.device_count())')"
[[ "$gpu_count" -ge 1 ]] || { echo "Enable a Kaggle GPU accelerator first." >&2; exit 1; }
batch_size="${BATCH_SIZE:-4}"
if [[ "$gpu_count" -ge 2 && -z "${BATCH_SIZE:-}" ]]; then
  batch_size=8
fi

echo "CUDA GPUs: $gpu_count | batch size: $batch_size | workers: $workers"
"$python_bin" -u - "$output_dir/checkpoint.pt" <<'PY'
import sys
import torch

checkpoint = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
assert checkpoint["frames"] == 32 and checkpoint["period"] == 2
print(f'Resuming after epoch {checkpoint["epoch"] + 1} of 45; optimizer and scheduler will be restored.', flush=True)
for i in range(torch.cuda.device_count()):
    print(f'GPU {i}: {torch.cuda.get_device_name(i)}', flush=True)
PY

cd "$repo_dir/dynamic-master"
export PYTHONUNBUFFERED=1
exec "$python_bin" -u -m echonet video \
  --data_dir "$data_dir" --output "$output_dir" \
  --model_name r2plus1d_18 --frames 32 --period 2 \
  --random --batch_size "$batch_size" --num_workers "$workers" \
  --num_epochs "$epochs" --device cuda --skip_test --max_hours "$max_hours" \
  --early_stopping_patience "$patience" --min_epochs "$min_epochs"
