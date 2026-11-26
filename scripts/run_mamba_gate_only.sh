#!/usr/bin/env bash
# Isolate the gate change while keeping the original training mixture.
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"
mkdir -p outputs/mamba_gate_only
exec python -u scripts/train_mamba.py \
  --device cuda --epochs 45 --batch-size 4 --workers 4 \
  --identity-unit-gap \
  --output outputs/mamba_gate_only
