#!/usr/bin/env bash
# New experiment; preserves outputs/mamba_full and its old checkpoint behavior.
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"
mkdir -p outputs/mamba_v2
exec python -u scripts/train_mamba.py \
  --device cuda --epochs 45 --batch-size 4 --workers 4 \
  --identity-unit-gap --complete-prob 0.5 \
  --output outputs/mamba_v2
