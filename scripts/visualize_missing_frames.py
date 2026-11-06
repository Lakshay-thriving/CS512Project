import argparse
import pathlib
import matplotlib.pyplot as plt
import torch
import numpy as np

from src.dataset import EchoNetDataset
from src.missing_frames import simulate_missing_frames


def _plot_frames(ax, clip, title):
    """Plot a grid of frames from a clip (C,T,H,W) tensor.
    Shows first 8 frames for brevity.
    """
    C, T, H, W = clip.shape
    n_plot = min(T, 8)
    for i in range(n_plot):
        frame = clip[:, i, :, :].permute(1, 2, 0).cpu().numpy()
        ax[i].imshow(frame)
        ax[i].axis('off')
        ax[i].set_title(f"{title}\nFrame {i}")
    # Hide unused subplots
    for j in range(n_plot, 8):
        ax[j].axis('off')


def main():
    parser = argparse.ArgumentParser(description="Visualize missing‑frame simulation on an EchoNet‑Dynamic video.")
    parser.add_argument(
        "--data-dir",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parents[2] / "data" / "raw" / "EchoNet-Dynamic",
        help="Root directory containing the dataset CSVs and Videos folder.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="VAL",
        help="Dataset split to sample from (TRAIN, VAL, TEST).",
    )
    parser.add_argument(
        "--missing-perc",
        type=float,
        default=25.0,
        help="Percentage of frames to zero‑out (0‑100).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible missing‑frame selection.",
    )
    args = parser.parse_args()

    # Load a single clip from the dataset (first video in the requested split)
    dataset = EchoNetDataset(args.data_dir, split=args.split.upper())
    clip, ef, video_name = dataset[0]  # clip shape (C,T,H,W)

    # Apply missing‑frame simulation
    clip_missing, mask = simulate_missing_frames(clip, args.missing_perc, seed=args.seed)

    # Prepare visualization grid (8 frames per row)
    fig, axs = plt.subplots(2, 8, figsize=(16, 4))
    axs = axs.ravel()
    # Original frames
    _plot_frames(axs[:8], clip, "Original")
    # Missing‑frame clip
    _plot_frames(axs[8:], clip_missing, f"Missing {args.missing_perc}%")
    plt.suptitle(f"Video: {video_name} | EF={ef:.2f} | Mask: {mask.tolist()}")
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    output_dir = pathlib.Path(__file__).resolve().parents[1] / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "missing_frame_visualization.png"
    plt.savefig(out_path, dpi=150)
    print(f"Visualization saved to {out_path}")

if __name__ == "__main__":
    main()
