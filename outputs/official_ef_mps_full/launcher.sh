#!/usr/bin/env bash
# Run the authors' complete-video EF baseline on Apple Silicon MPS.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$script_dir/.." && pwd)"
data_dir="${DATA_DIR:-$repo_dir/EchoNet-Dynamic}"
python_bin="$("${PYTHON_BIN:-python3}" -c 'import sys; print(sys.executable)')"
epochs="${EPOCHS:-45}"
batch_size="${BATCH_SIZE:-4}"
num_workers="${NUM_WORKERS:-0}"
train_patients="${TRAIN_PATIENTS:-}"
run_test="${RUN_TEST:-1}"
pretrained="${PRETRAINED:-1}"
output_dir="${OUTPUT_DIR:-$repo_dir/outputs/official_ef_mps_train${train_patients:-all}_epochs${epochs}}"
if [[ "$data_dir" != /* ]]; then
  data_dir="$repo_dir/$data_dir"
fi
if [[ "$output_dir" != /* ]]; then
  output_dir="$repo_dir/$output_dir"
fi
test_args=(--run_test)
if [[ "$run_test" == 0 ]]; then
  test_args=(--skip_test)
fi
weight_args=(--pretrained)
if [[ "$pretrained" == 0 ]]; then
  weight_args=(--random)
fi

for required in "$data_dir/FileList.csv" "$data_dir/VolumeTracings.csv" "$data_dir/Videos"; do
  if [[ ! -e "$required" ]]; then
    echo "Missing dataset input: $required" >&2
    exit 1
  fi
done

"$python_bin" - <<'PY'
import importlib.util
import sys

required = ('torch', 'torchvision', 'cv2', 'skimage', 'sklearn',
            'pandas', 'numpy', 'click', 'tqdm', 'matplotlib')
missing = [name for name in required if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit('Python environment is missing: ' + ', '.join(missing))
import torch
if not torch.backends.mps.is_available():
    raise SystemExit('MPS GPU is unavailable in this Python environment.')
print(f'Using PyTorch {torch.__version__} on MPS', flush=True)
PY

mkdir -p "$output_dir" "$repo_dir/outputs/.matplotlib"
export MPLCONFIGDIR="$repo_dir/outputs/.matplotlib"
cd "$repo_dir/dynamic-master"
cmd=("$python_bin" -m echonet video
  --data_dir "$data_dir"
  --output "$output_dir"
  --model_name r2plus1d_18
  --frames 32 --period 2
  "${weight_args[@]}" --batch_size "$batch_size"
  --num_workers "$num_workers"
  --num_epochs "$epochs" --device mps "${test_args[@]}")
if [[ -n "$train_patients" ]]; then
  cmd+=(--num_train_patients "$train_patients")
fi
exec /usr/bin/caffeinate -dimsu "${cmd[@]}"
