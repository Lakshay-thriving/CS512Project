import pathlib
import sys
import pytest
import torch

# Ensure the project root (containing src/) is on the import path
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.dataset import EchoNetDataset

# Dataset location – assumed to be `data/raw/EchoNet-Dynamic` under the project root
DATA_ROOT = pathlib.Path.cwd() / "data" / "raw" / "EchoNet-Dynamic"

@pytest.fixture(scope="module")
def dataset_root():
    assert DATA_ROOT.is_dir(), f"Dataset root not found at {DATA_ROOT}"
    return DATA_ROOT

def test_split_counts(dataset_root):
    meta_path = dataset_root / "FileList.csv"
    assert meta_path.is_file()
    import pandas as pd
    meta = pd.read_csv(meta_path)
    for split in ["TRAIN", "VAL", "TEST"]:
        expected = len(meta[meta["Split"] == split])
        ds = EchoNetDataset(dataset_root, split=split, clip_len=32, stride=2)
        assert len(ds) == expected, f"Unexpected number of samples for {split}"

def test_sample_shape_and_range(dataset_root):
    ds = EchoNetDataset(dataset_root, split="TRAIN", clip_len=32, stride=2)
    clip, ef, fname = ds[0]
    assert isinstance(clip, torch.Tensor)
    assert clip.shape == (3, 32, clip.shape[2], clip.shape[3])
    assert clip.min() >= 0.0 and clip.max() <= 1.0
    assert isinstance(ef, torch.Tensor) and ef.dtype == torch.float32
    assert isinstance(fname, str)

def test_padding_for_short_video(dataset_root, monkeypatch):
    ds = EchoNetDataset(dataset_root, split="TRAIN", clip_len=32, stride=2)
    def fake_load(self, video_path):
        import numpy as np
        return np.random.randint(0, 256, size=(5, 64, 64, 3), dtype=np.uint8)
    monkeypatch.setattr(EchoNetDataset, "_load_video", fake_load, raising=False)
    clip, _, _ = ds[0]
    assert clip.shape[1] == 32
    # The first padded frame (index 5) should equal the last original frame (index 4)
    assert torch.allclose(clip[:, 4, :, :], clip[:, 5, :, :])
