"""Show baseline and original gap-aware Mamba EF predictions on one EchoNet video.

Run from the project root:
    .venv/bin/python scripts/demo_mamba_video.py
    .venv/bin/python scripts/demo_mamba_video.py --missing 50 --show
"""

import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import torch
from torchvision.models.video import r2plus1d_18

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.mamba_ef import MambaEF
from src.missing_frames import make_mask


def choose_video(data_dir):
    labels = data_dir / "FileList.csv"
    if not labels.exists():
        raise FileNotFoundError(f"Pass --video or add {labels}")
    with labels.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["Split"].upper() != "TEST":
                continue
            name = row["FileName"]
            path = data_dir / "Videos" / (name if Path(name).suffix else name + ".avi")
            if path.exists():
                return path, float(row["EF"])
    raise FileNotFoundError(f"No TEST video found under {data_dir / 'Videos'}")


def video_label(video_path, data_dir):
    labels = data_dir / "FileList.csv"
    if not labels.exists():
        return None
    with labels.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if Path(row["FileName"]).stem == video_path.stem:
                return float(row["EF"])
    return None


def report_clip_seed(video_path):
    """Use the paired TEST clip when this video is in the saved evaluation."""
    predictions = ROOT / "paired_test/predictions.csv"
    if not predictions.exists():
        return None
    with predictions.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["filename"] == video_path.name:
                return int(row["clip_seed"])
    return None


def read_video(video_path):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame.shape[:2] != (112, 112):
            raise ValueError(f"Expected 112x112 EchoNet frames; got {frame.shape[1]}x{frame.shape[0]}")
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    capture.release()
    if not frames:
        raise ValueError(f"No frames in video: {video_path}")
    return np.stack(frames)


def make_clip(frames, mean, std, clip_seed=None):
    # Match EchoNet's 32-frame, stride-2 input. For a presentation demo, use
    # the saved paired-TEST clip when available; otherwise use the center clip.
    # Short videos are padded with zero after normalization, as in training.
    normalized = (frames.astype(np.float32) - mean[None, None, None, :]) / std[None, None, None, :]
    if len(normalized) < 64:
        normalized = np.concatenate(
            [normalized, np.zeros((64 - len(normalized), 112, 112, 3), np.float32)]
        )
    start = (len(normalized) - 63) // 2 if clip_seed is None else int(
        np.random.RandomState(clip_seed).choice(len(normalized) - 63, 1)[0])
    indices = start + 2 * np.arange(32)
    clip = np.ascontiguousarray(normalized[indices].transpose(3, 0, 1, 2))
    return torch.from_numpy(clip), indices


def draw_preview(frames, clip_indices, conditions, label, output):
    width, height = 470 * len(conditions), 460
    canvas = np.full((height, width, 3), (246, 248, 250), np.uint8)
    frame_pos = 16
    source = frames[min(int(clip_indices[frame_pos]), len(frames) - 1)]
    image = cv2.resize(cv2.cvtColor(source, cv2.COLOR_RGB2BGR), (300, 300))
    for col, (name, baseline_ef, mamba_ef, mask) in enumerate(conditions):
        x = 470 * col
        cv2.putText(canvas, name, (x + 25, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 40), 2)
        cv2.putText(canvas, f"Baseline: {baseline_ef:.2f}%  Mamba: {mamba_ef:.2f}%", (x + 25, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (35, 100, 40), 2)
        if label is not None:
            cv2.putText(canvas, f"Dataset EF label: {label:.2f}%", (x + 25, 91),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (75, 75, 75), 1)
        tile = image if mask[frame_pos] else np.full_like(image, 170)
        canvas[101:401, x + 85:x + 385] = tile
        if not mask[frame_pos]:
            cv2.putText(canvas, "NOT FED TO MODEL", (x + 97, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.59, (35, 35, 35), 2)
        for pos, kept in enumerate(mask):
            left = x + 25 + 13 * pos
            bar_color = (80, 160, 80) if kept else (170, 170, 170)
            cv2.rectangle(canvas, (left, 404), (left + 10, 425), bar_color, -1)
        cv2.putText(canvas, "Gray = display placeholder, not model input", (x + 25, 447),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (65, 65, 65), 1)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), canvas):
        raise RuntimeError(f"Could not save {output}")


def draw_video(frames, clip_indices, conditions, label, output, repeats):
    """Save a replayable annotated clip showing the 32 sampled positions."""
    output.parent.mkdir(parents=True, exist_ok=True)
    width = 470 * len(conditions)
    # OpenCV's mp4v codec can render as a green screen in macOS QuickTime.
    # Write Motion JPEG first, then let macOS convert it to a compatible M4V.
    converter = shutil.which("avconvert")
    with tempfile.TemporaryDirectory(prefix="mamba-demo-") as temp_dir:
        intermediate = Path(temp_dir) / "frames.avi"
        writer = cv2.VideoWriter(str(intermediate), cv2.VideoWriter_fourcc(*"MJPG"),
                                 8, (width, 530))
        if not writer.isOpened():
            raise RuntimeError("Could not create the intermediate demo video")
        try:
            for _ in range(repeats):
                for clip_pos, frame_idx in enumerate(clip_indices):
                    source = frames[min(int(frame_idx), len(frames) - 1)]
                    image = cv2.resize(cv2.cvtColor(source, cv2.COLOR_RGB2BGR), (400, 400))
                    canvas = np.full((530, width, 3), (245, 247, 249), np.uint8)
                    for col, (name, baseline_ef, mamba_ef, mask) in enumerate(conditions):
                        x = 470 * col
                        tile = image if mask[clip_pos] else np.full_like(image, 170)
                        canvas[125:525, x + 35:x + 435] = tile
                        cv2.putText(canvas, name, (x + 20, 31),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.67, (40, 40, 40), 2)
                        cv2.putText(canvas, f"Baseline: {baseline_ef:.2f}%  Mamba: {mamba_ef:.2f}%",
                                    (x + 20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (35, 100, 40), 2)
                        if label is not None:
                            cv2.putText(canvas, f"Dataset EF label: {label:.2f}%", (x + 20, 96),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.56, (65, 65, 65), 1)
                        if not mask[clip_pos]:
                            cv2.putText(canvas, "NOT FED TO MODEL", (x + 75, 300),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.73, (30, 30, 30), 2)
                    writer.write(canvas)
        finally:
            writer.release()
        if converter:
            result = output.with_suffix(".m4v")
            subprocess.run([converter, "--source", str(intermediate), "--preset",
                            "PresetHighestQuality", "--output", str(result), "--replace"],
                           check=True, stdout=subprocess.DEVNULL)
        else:
            result = output.with_suffix(".avi")
            shutil.copyfile(intermediate, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, help="Path to one EchoNet AVI; default: first available TEST video")
    parser.add_argument("--data", type=Path, default=ROOT / "EchoNet-Dynamic")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "outputs/mamba_full/best.pt")
    parser.add_argument("--baseline-checkpoint", type=Path, default=ROOT / "echonet_ef_full/best.pt")
    parser.add_argument("--normalization-config", type=Path, default=ROOT / "paired_test/config.json",
                        help="Saved baseline normalization from the paired evaluation")
    parser.add_argument("--missing", type=int, choices=(0, 10, 25, 50, 75), default=25,
                        help="Also predict after removing this percentage of frames")
    parser.add_argument("--pattern", choices=("both", "random", "block"), default="both")
    parser.add_argument("--seed", type=int,
                        help="Override the mask seed; default matches the saved paired TEST evaluation")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/demo_mamba/demo.png")
    parser.add_argument("--video-output", type=Path, default=ROOT / "outputs/demo_mamba/demo.m4v")
    parser.add_argument("--repeats", type=int, default=3,
                        help="Replay the 4-second clip this many times in the saved video (default: 3)")
    parser.add_argument("--show", action="store_true", help="Play the annotated video on macOS")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")

    if args.video:
        video_path = args.video.expanduser().resolve()
        label = video_label(video_path, args.data)
    else:
        video_path, label = choose_video(args.data)
    if not video_path.exists():
        parser.error(f"Video not found: {video_path}")
    if not args.checkpoint.exists():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    if not args.baseline_checkpoint.exists():
        parser.error(f"Baseline checkpoint not found: {args.baseline_checkpoint}")
    if not args.normalization_config.exists():
        parser.error(f"Normalization config not found: {args.normalization_config}")
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device_name)

    # Load only a checkpoint you trust: torch.load restores Python objects.
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = MambaEF(pretrained=False,
                    identity_unit_gap=checkpoint.get("config", {}).get("identity_unit_gap", False))
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    baseline_checkpoint = torch.load(args.baseline_checkpoint, map_location="cpu", weights_only=False)
    if baseline_checkpoint.get("frames") != 32 or baseline_checkpoint.get("period") != 2:
        parser.error("Expected the 32-frame, stride-2 baseline checkpoint")
    baseline = r2plus1d_18(weights=None)
    baseline.fc = torch.nn.Linear(baseline.fc.in_features, 1)
    baseline.load_state_dict({key.removeprefix("module."): value
                              for key, value in baseline_checkpoint["state_dict"].items()})
    baseline.to(device).eval()
    normalization = json.loads(args.normalization_config.read_text())
    baseline_mean = np.asarray(normalization["baseline_mean"], np.float32)
    baseline_std = np.asarray(normalization["baseline_std"], np.float32)
    mean = np.asarray(checkpoint["mean"], np.float32)
    std = np.asarray(checkpoint["std"], np.float32)
    frames = read_video(video_path)
    clip_seed = report_clip_seed(video_path)
    clip, frame_indices = make_clip(frames, mean, std, clip_seed)
    clip = clip.unsqueeze(0).to(device)
    baseline_clip, _ = make_clip(frames, baseline_mean, baseline_std, clip_seed)
    baseline_clip = baseline_clip.unsqueeze(0).to(device)
    conditions = []
    with torch.inference_mode():
        complete_ef = float(model(clip).item())
        baseline_complete = float(baseline(baseline_clip).item())
        conditions.append(("Complete", baseline_complete, complete_ef, [True] * 32))
        if args.missing:
            patterns = ("random", "block") if args.pattern == "both" else (args.pattern,)
            for pattern in patterns:
                mask_seed = args.seed if args.seed is not None else (
                    clip_seed + args.missing * 10 + (10000 if pattern == "block" else 0)
                    if clip_seed is not None else 42)
                mask = make_mask(32, args.missing / 100, pattern, mask_seed)
                observed = mask.nonzero().flatten().to(device)
                mamba_ef = float(model(clip.index_select(2, observed), times=observed[None]).item())
                baseline_ef = float(baseline(baseline_clip.index_select(2, observed)).item())
                name = "Scattered" if pattern == "random" else "Block"
                conditions.append((name, baseline_ef, mamba_ef, mask.tolist()))

    draw_preview(frames, frame_indices, conditions, label, args.output)
    video_output = draw_video(frames, frame_indices, conditions, label,
                              args.video_output, args.repeats)
    print(f"Video: {video_path}")
    print(f"Clip: {'saved paired TEST seed ' + str(clip_seed) if clip_seed is not None else 'center clip'}")
    for name, baseline_ef, mamba_ef, _ in conditions:
        print(f"{name} | baseline: {baseline_ef:.2f}% EF | Mamba: {mamba_ef:.2f}% EF")
    if label is not None:
        print(f"EchoNet EF label: {label:.2f}%")
    print(f"Preview: {args.output.resolve()}")
    print(f"Annotated video: {video_output.resolve()}")
    if args.show:
        if sys.platform != "darwin":
            parser.error("--show currently works on macOS; open the video file manually")
        subprocess.run(["open", "-a", "QuickTime Player", str(video_output.resolve())], check=True)


if __name__ == "__main__":
    main()
