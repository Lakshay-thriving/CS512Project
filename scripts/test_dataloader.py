import pathlib
import sys
import torch
from torch.utils.data import DataLoader

# Ensure the project root (echonet-mamba) is on the import path so that `src` can be imported
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import EchoNetDataset

# Root directory containing the EchoNet-Dynamic dataset
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "EchoNet-Dynamic"

def test_split(split: str, batch_size: int = 2):
    print(f"\n--- Testing split: {split} ---")
    dataset = EchoNetDataset(DATA_DIR, split=split)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    for batch_idx, (clips, efs, names) in enumerate(loader):
        print(f"Batch {batch_idx}: clips.shape={clips.shape}, efs.shape={efs.shape}, names={list(names)}")
        # Expected tensor shape: (B, C, T, H, W)
        assert clips.dim() == 5, "Clips tensor must be 5‑D (B, C, T, H, W)"
        B, C, T, H, W = clips.shape
        assert C == 3, "Channel dimension must be 3 (RGB)"
        assert T == 32, "Temporal dimension must be 32 frames"
        assert H == 112 and W == 112, "Spatial dimensions must be 112×112"
        assert clips.dtype == torch.float32, "Clips must be float32"
        assert torch.all((clips >= 0) & (clips <= 1)), "Pixel values must be in [0, 1]"
        assert efs.dtype == torch.float32, "EF labels must be float32"
        assert torch.all((efs >= 0) & (efs <= 100)), "EF values must be within plausible range"
        # Stop after first batch for quick test
        break
    print("Split test passed.")

if __name__ == "__main__":
    for split_name in ["TRAIN", "VAL", "TEST"]:
        test_split(split_name)
