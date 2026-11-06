"""
device.py
---------
Automatic PyTorch device selection.

Priority order:
  1. CUDA  – NVIDIA GPU (requires CUDA-enabled PyTorch build)
  2. MPS   – Apple Silicon GPU (macOS only, requires MPS-enabled PyTorch build)
  3. CPU   – fallback, always available

Usage
-----
    from src.device import get_device

    device = get_device()          # returns a torch.device
    tensor = torch.zeros(3).to(device)
"""

import torch


def get_device() -> torch.device:
    """Return the best available PyTorch device.

    Checks for CUDA, then MPS, then falls back to CPU.

    Returns
    -------
    torch.device
        The best available device.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        print(f"[device] CUDA available -> using GPU: {gpu_name}")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("[device] MPS available -> using Apple Silicon GPU")
    else:
        device = torch.device("cpu")
        print("[device] No GPU detected -> using CPU")

    return device


def device_summary() -> dict:
    """Return a dictionary describing the selected device and its capabilities.

    Returns
    -------
    dict
        Keys: device, cuda_available, mps_available, cuda_device_count,
              cuda_device_name (if CUDA), cuda_capability (if CUDA).
    """
    info: dict = {
        "device": str(get_device()),
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
    }

    if torch.cuda.is_available():
        info["cuda_device_name"] = torch.cuda.get_device_name(0)
        info["cuda_capability"] = torch.cuda.get_device_capability(0)

    return info


if __name__ == "__main__":
    summary = device_summary()
    print("\nDevice Summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
