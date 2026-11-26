import pathlib
import random
from typing import List, Tuple, Optional

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class EchoNetDataset(Dataset):
    """PyTorch Dataset for the EchoNet‑Dynamic echocardiography videos.

    Parameters
    ----------
    data_dir: pathlib.Path
        Directory that contains ``FileList.csv`` and the ``Videos`` folder.
    split: str, optional
        One of ``"TRAIN"``, ``"VAL"`` or ``"TEST"``. Determines which rows of the
        metadata CSV are used. Default is ``"TRAIN"``.
    clip_len: int, optional
        Number of frames to return. Default ``32``.
    stride: int, optional
        Temporal stride between frames. Default ``2`` (i.e. every second frame).
    transform: callable, optional
        Optional transform applied to the video tensor (e.g. augmentation). Not
        used in the current implementation.
    """

    def __init__(
        self,
        data_dir: pathlib.Path,
        split: str = "TRAIN",
        clip_len: int = 32,
        stride: int = 2,
        transform: Optional[callable] = None,
    ) -> None:
        self.data_dir = pathlib.Path(data_dir)
        self.videos_dir = self.data_dir / "Videos"
        self.clip_len = clip_len
        self.stride = stride
        self.transform = transform
        # Load metadata
        meta_path = self.data_dir / "FileList.csv"
        if not meta_path.is_file():
            raise FileNotFoundError(f"FileList.csv not found at {meta_path}")
        meta = pd.read_csv(meta_path)
        if "Split" not in meta.columns:
            raise KeyError("'Split' column missing in FileList.csv")
        self.split = split.upper()
        self.meta = meta[meta["Split"].astype(str).str.upper() == self.split].reset_index(drop=True)
        # Pre‑compute list of filenames for quick access
        self.filenames: List[str] = self.meta["FileName"].astype(str).tolist()
        self.efs: List[float] = self.meta["EF"].astype(float).tolist()
        if len(self.filenames) == 0:
            raise ValueError(f"No videos found for split '{self.split}'")

    def __len__(self) -> int:
        return len(self.filenames)

    def _load_video(self, video_path: pathlib.Path) -> np.ndarray:
        """Load an AVI video with OpenCV and return an RGB uint8 array.

        Returns
        -------
        np.ndarray
            Shape ``(N, H, W, 3)`` where ``N`` is the number of frames.
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV could not open video {video_path}")
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            # Convert BGR -> RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        cap.release()
        if not frames:
            raise RuntimeError(f"No frames read from video {video_path}")
        return np.stack(frames)  # (N, H, W, 3)

    def _select_clip_indices(self, total_frames: int, training: bool) -> List[int]:
        """Return a list of frame indices for a clip.

        Parameters
        ----------
        total_frames: int
            Number of frames in the video.
        training: bool
            If ``True`` a random start is used, otherwise the centre clip.
        """
        required = (self.clip_len - 1) * self.stride + 1
        if total_frames >= required:
            if training:
                max_start = total_frames - required
                start = random.randint(0, max_start)
            else:
                # deterministic centre clip
                start = (total_frames - required) // 2
            indices = [start + i * self.stride for i in range(self.clip_len)]
        else:
            # Video too short – use all available frames and pad with last frame
            indices = list(range(0, total_frames, self.stride))
            # Pad until we have clip_len frames
            while len(indices) < self.clip_len:
                indices.append(total_frames - 1)  # repeat last frame index
        return indices

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        filename = self.filenames[idx]
        ef = self.efs[idx]
        video_path = self.videos_dir / (filename if filename.lower().endswith(".avi") else f"{filename}.avi")
        frames_np = self._load_video(video_path)  # (N, H, W, 3)
        total_frames = frames_np.shape[0]
        training = self.split == "TRAIN"
        indices = self._select_clip_indices(total_frames, training)
        clip = frames_np[indices]  # (clip_len, H, W, 3)
        # Normalise to [0, 1] and convert to torch tensor (C, T, H, W)
        clip = torch.from_numpy(clip.astype(np.float32) / 255.0)  # (T, H, W, C)
        clip = clip.permute(3, 0, 1, 2)  # (C, T, H, W)
        if self.transform is not None:
            clip = self.transform(clip)
        ef_tensor = torch.tensor(ef, dtype=torch.float32)
        return clip, ef_tensor, filename
