#!/usr/bin/env bash
# Run after activating a fresh Python 3.11 Conda environment on the GPU server.
set -euo pipefail

project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$project"

python - <<'PY'
import sys
if sys.version_info[:2] != (3, 11):
    raise SystemExit(f"Use Python 3.11, found {sys.version.split()[0]}")
print("Installing into", sys.executable)
PY

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi is unavailable; check that this is an NVIDIA GPU server." >&2
  exit 1
fi

driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1 | tr -d ' ')"
cuda_wheel="$(python - "$driver" <<'PY'
import sys
parts = tuple(int(x) for x in sys.argv[1].split("."))
if parts >= (530, 30, 2):
    print("cu121")
elif parts >= (520, 61, 5):
    print("cu118")
else:
    raise SystemExit(f"NVIDIA driver {sys.argv[1]} is too old for these PyTorch wheels")
PY
)"
echo "NVIDIA driver $driver; installing PyTorch 2.5.1 / torchvision 0.20.1 ($cuda_wheel)"

python -m pip install --upgrade pip
python -m pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url "https://download.pytorch.org/whl/$cuda_wheel"
python -m pip install -r requirements_runtime.txt
python -m pip check

python - <<'PY'
import sys
import torch
import torchvision
import cv2, numpy, pandas, scipy, sklearn, skimage, matplotlib, tqdm, click
sys.path.insert(0, "dynamic-master")
import echonet
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable in this environment")
x = torch.randn(128, 128, device="cuda")
print("Torch:", torch.__version__, "Torchvision:", torchvision.__version__)
print("GPU:", torch.cuda.get_device_name(0))
print("GPU matrix test:", (x @ x).mean().item())
print("EchoNet import: OK")
PY
