#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project="$script_dir"
if [[ ! -f "$project/src/mamba_ef.py" ]]; then
  project="$(cd -- "$script_dir/../.." && pwd)"
fi
cd "$project"

output="${OUTPUT_DIR:-outputs/phase_consistency}"
mkdir -p "$output"

# Fine-tune the bundled original Mamba checkpoint; a matched lambda=0 run
# separates the effect of the new loss from the effect of extra training.
python -u "$script_dir/train.py" \
  --data "${DATA_DIR:-EchoNet-Dynamic}" \
  --output "$output" \
  --device cuda --epochs "${EPOCHS:-45}" \
  --batch-size "${BATCH_SIZE:-4}" --workers "${WORKERS:-4}" \
  --consistency-weight "${CONSISTENCY_WEIGHT:-0.25}" \
  --init-checkpoint outputs/mamba_full/best.pt \
  "$@"
