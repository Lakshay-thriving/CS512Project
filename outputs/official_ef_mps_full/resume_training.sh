#!/usr/bin/env bash
set -euo pipefail

repo_dir="/Users/adithya/Desktop/Projects/AI project/CS512Project"
cd "$repo_dir"

export PYTHON_BIN="$repo_dir/.venv/bin/python"
export EPOCHS=45
export BATCH_SIZE=4
export NUM_WORKERS=2
export RUN_TEST=1
export OUTPUT_DIR="$repo_dir/outputs/official_ef_mps_full"

exec /bin/bash "$repo_dir/scripts/run_official_ef_mps.sh" >> "$repo_dir/outputs/official_ef_mps_full_console.log" 2>&1
