"""
visualize_samples.py
--------------------
EchoNet-Dynamic video visualization script.

Loads a single echocardiography video, displays selected frames in a grid,
overlays the EF label, and saves the figure to outputs/.

Usage (from project root):
    python scripts/visualize_samples.py
    python scripts/visualize_samples.py --video 0X1A2B3C4D5E6F7890
    python scripts/visualize_samples.py --video 0X1A2B3C4D5E6F7890 --n-frames 12
    python scripts/visualize_samples.py --data-dir data/raw --n-frames 9

Arguments:
    --data-dir   Path to the raw dataset directory (default: data/raw)
    --video      FileName (without .avi) to visualize; defaults to the first
                 training video in FileList.csv
    --n-frames   Number of frames to display in the grid (default: 12)
    --output-dir Directory to save the figure (default: outputs/)
"""

import argparse
import pathlib
import sys
import math

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Third-party imports
# ---------------------------------------------------------------------------
try:
    import cv2
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")   # non-interactive backend — safe on any system
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
except ImportError as exc:
    print(f"[ERROR] Missing dependency: {exc}")
    print("        Run:  pip install opencv-python numpy pandas matplotlib")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------

def load_video_frames(video_path: pathlib.Path) -> np.ndarray:
    """Read all frames from an AVI file as a uint8 RGB array.

    Returns
    -------
    np.ndarray
        Shape (N, H, W, 3), dtype=uint8, RGB channel order.

    Raises
    ------
    FileNotFoundError
        If the video file does not exist.
    RuntimeError
        If OpenCV cannot open or read the file.
    """
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open: {video_path}")

    fps      = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()

    if not frames:
        raise RuntimeError(f"No frames could be read from: {video_path}")

    return np.stack(frames), fps, width, height


def select_evenly_spaced(total: int, n: int) -> list[int]:
    """Return n evenly-spaced frame indices spanning [0, total)."""
    if n >= total:
        return list(range(total))
    step = total / n
    return [int(round(i * step)) for i in range(n)]


def visualize_video(
    video_path: pathlib.Path,
    ef: float | None,
    n_frames: int,
    output_dir: pathlib.Path,
) -> pathlib.Path:
    """Load a video, plot a frame grid, and save to output_dir.

    Parameters
    ----------
    video_path : Path
        Path to the .avi file.
    ef : float or None
        Ejection Fraction label from FileList.csv, or None if unavailable.
    n_frames : int
        Number of frames to show in the grid.
    output_dir : Path
        Directory where the PNG will be saved.

    Returns
    -------
    Path
        Path to the saved PNG file.
    """
    frames, fps, width, height = load_video_frames(video_path)
    total_frames = len(frames)
    indices      = select_evenly_spaced(total_frames, n_frames)
    selected     = frames[indices]

    # Grid layout: aim for roughly square
    n_cols = math.ceil(math.sqrt(n_frames))
    n_rows = math.ceil(n_frames / n_cols)

    fig_w = n_cols * 2.5
    fig_h = n_rows * 2.5 + 1.0    # +1 for title

    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="#111111")

    # Title
    stem     = video_path.stem
    ef_str   = f"EF = {ef:.1f}%" if ef is not None else "EF = N/A"
    title    = (
        f"EchoNet-Dynamic  |  {stem}\n"
        f"{ef_str}   |   {total_frames} frames  |  {fps:.1f} FPS  |  {width}x{height} px"
    )
    fig.suptitle(title, color="white", fontsize=10, fontweight="bold", y=0.98)

    gs = gridspec.GridSpec(
        n_rows, n_cols,
        figure=fig,
        hspace=0.08,
        wspace=0.05,
        top=0.88,
        bottom=0.02,
        left=0.02,
        right=0.98,
    )

    for plot_idx, (frame_idx, frame) in enumerate(zip(indices, selected)):
        row = plot_idx // n_cols
        col = plot_idx % n_cols
        ax  = fig.add_subplot(gs[row, col])

        ax.imshow(frame, cmap="gray" if frame.ndim == 2 else None,
                  interpolation="bilinear")
        ax.set_title(f"f={frame_idx}", color="#aaaaaa", fontsize=7, pad=2)
        ax.axis("off")
        for spine in ax.spines.values():
            spine.set_edgecolor("#444444")

    # Hide any unused subplot cells
    for empty_idx in range(n_frames, n_rows * n_cols):
        row = empty_idx // n_cols
        col = empty_idx % n_cols
        ax  = fig.add_subplot(gs[row, col])
        ax.axis("off")
        ax.set_facecolor("#111111")

    # Save
    output_dir.mkdir(parents=True, exist_ok=True)
    out_name = f"vis_{stem}_{n_frames}frames.png"
    out_path = output_dir / out_name
    fig.savefig(str(out_path), dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    return out_path


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize a sample EchoNet-Dynamic echocardiography video.",
    )
    parser.add_argument(
        "--data-dir",
        type=pathlib.Path,
        default=PROJECT_ROOT / "data" / "raw" / "EchoNet-Dynamic",
        help="Path to the directory containing Videos/ and FileList.csv",
    )
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="FileName (without .avi) to visualize. Defaults to first TRAIN video.",
    )
    parser.add_argument(
        "--n-frames",
        type=int,
        default=12,
        help="Number of frames to include in the grid (default: 12)",
    )
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=PROJECT_ROOT / "outputs",
        help="Directory to save the visualization PNG (default: outputs/)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    data_dir    = args.data_dir
    videos_dir  = data_dir / "Videos"
    filelist_path = data_dir / "FileList.csv"
    output_dir  = args.output_dir

    # ── Guard: data directory ────────────────────────────────────────────────
    print("=" * 64)
    print("  EchoNet-Dynamic Video Visualizer")
    print("=" * 64)

    if not data_dir.exists():
        print(f"\n[ERROR] Data directory not found: {data_dir}")
        print("  See data/README.md for download instructions.")
        sys.exit(2)

    if not filelist_path.exists():
        print(f"\n[ERROR] FileList.csv not found: {filelist_path}")
        print("  Extract the dataset ZIP into data/raw/")
        sys.exit(2)

    if not videos_dir.exists():
        print(f"\n[ERROR] Videos/ directory not found: {videos_dir}")
        sys.exit(2)

    # ── Load metadata ────────────────────────────────────────────────────────
    fl = pd.read_csv(filelist_path)
    print(f"\n  Loaded FileList.csv  ({len(fl)} videos)")

    # ── Resolve target video ─────────────────────────────────────────────────
    def make_video_path(name: str) -> pathlib.Path:
        n = str(name)
        if not n.lower().endswith(".avi"):
            n += ".avi"
        return videos_dir / n

    if args.video is not None:
        # User-specified
        target_name = args.video.replace(".avi", "").replace(".AVI", "")
        # Look up EF
        match = fl[fl["FileName"].astype(str).str.replace(".avi", "").str.replace(".AVI", "") == target_name]
        if match.empty:
            print(f"\n[WARN] '{target_name}' not found in FileList.csv. Proceeding without EF label.")
            ef_value = None
        else:
            ef_value = float(match.iloc[0]["EF"]) if "EF" in match.columns else None
    else:
        # Default: first TRAIN video that actually exists on disk
        train_rows = fl[fl["Split"] == "TRAIN"] if "Split" in fl.columns else fl
        target_name = None
        ef_value    = None
        for _, row in train_rows.iterrows():
            name = str(row["FileName"]).replace(".avi", "").replace(".AVI", "")
            p    = make_video_path(name)
            if p.exists():
                target_name = name
                ef_value    = float(row["EF"]) if "EF" in fl.columns else None
                break

        if target_name is None:
            print("\n[ERROR] No TRAIN video files found on disk.")
            print("  Place the extracted dataset in data/raw/Videos/")
            sys.exit(2)

    video_path = make_video_path(target_name)
    print(f"\n  Target video : {target_name}")
    print(f"  Video path   : {video_path}")
    print(f"  EF label     : {ef_value:.2f}%" if ef_value is not None else "  EF label     : N/A")
    print(f"  Grid frames  : {args.n_frames}")

    # ── Load and report ──────────────────────────────────────────────────────
    print("\n  Loading video frames...")
    try:
        frames, fps, width, height = load_video_frames(video_path)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"\n[ERROR] {exc}")
        sys.exit(1)

    n_frames_actual = len(frames)
    print(f"\n  Frame count  : {n_frames_actual}")
    print(f"  Resolution   : {width} x {height} px")
    print(f"  FPS          : {fps:.2f}")
    print(f"  Duration     : {n_frames_actual / fps:.2f} s")

    # ── Build and save visualisation ─────────────────────────────────────────
    print(f"\n  Building {args.n_frames}-frame grid visualization...")
    out_path = visualize_video(
        video_path  = video_path,
        ef          = ef_value,
        n_frames    = min(args.n_frames, n_frames_actual),
        output_dir  = output_dir,
    )

    print(f"\n  [OK] Visualization saved -> {out_path}")
    print("\n" + "=" * 64)


if __name__ == "__main__":
    main()
