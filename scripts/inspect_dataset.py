"""
inspect_dataset.py
------------------
EchoNet-Dynamic dataset inspection script.

Reads the official metadata CSVs and reports:
  1. Available columns in FileList.csv
  2. Total video count
  3. Per-split video counts (TRAIN / VAL / TEST)
  4. EF statistics (min, max, mean, std)
  5. Missing EF labels
  6. Video file existence check (sample + full)
  7. Missing / unreadable video files
  8. Available columns in VolumeTracings.csv
  9. ED and ES frame indices per video
  10. Count of videos that have usable tracings

Usage (from project root):
    python scripts/inspect_dataset.py
    python scripts/inspect_dataset.py --data-dir data/raw
"""

import argparse
import pathlib
import sys
import textwrap

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Third-party imports — fail gracefully
# ---------------------------------------------------------------------------
try:
    import pandas as pd
    import numpy as np
    import cv2
except ImportError as exc:
    print(f"[ERROR] Missing dependency: {exc}")
    print("        Run:  pip install pandas numpy opencv-python")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def section(title: str) -> None:
    width = 64
    print(f"\n{'=' * width}")
    print(f"  {title}")
    print(f"{'=' * width}")


def ok(label: str, detail: str = "") -> None:
    msg = f"  [OK]  {label}"
    if detail:
        msg += f"  ->  {detail}"
    print(msg)


def warn(label: str, detail: str = "") -> None:
    msg = f"  [WARN]  {label}"
    if detail:
        msg += f"  ->  {detail}"
    print(msg)


def err(label: str, detail: str = "") -> None:
    msg = f"  [ERR]  {label}"
    if detail:
        msg += f"  ->  {detail}"
    print(msg)


def check_video_readable(video_path: pathlib.Path) -> bool:
    """Return True if OpenCV can open the video file and read at least one frame."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return False
    ret, _ = cap.read()
    cap.release()
    return ret


# ---------------------------------------------------------------------------
# Main inspection routine
# ---------------------------------------------------------------------------

def inspect(data_dir: pathlib.Path) -> None:

    filelist_path    = data_dir / "FileList.csv"
    tracings_path    = data_dir / "VolumeTracings.csv"
    videos_dir       = data_dir / "Videos"

    # ── Guard: data directory ────────────────────────────────────────────────
    section("0. Data Directory")
    if not data_dir.exists():
        err("Data directory not found", str(data_dir))
        print("\n  The dataset has not been downloaded yet.")
        print("  See data/README.md for complete download instructions.")
        sys.exit(2)
    ok("Data directory exists", str(data_dir))

    # ── 1. FileList.csv ───────────────────────────────────────────────────────
    section("1. FileList.csv — Columns and Shape")
    if not filelist_path.exists():
        err("FileList.csv not found", str(filelist_path))
        print("\n  Extract the dataset so that data/raw/FileList.csv exists.")
        sys.exit(2)

    fl = pd.read_csv(filelist_path)
    ok("FileList.csv loaded", f"shape = {fl.shape}")
    print(f"\n  Columns ({len(fl.columns)}):")
    for col in fl.columns:
        dtype = fl[col].dtype
        n_null = fl[col].isna().sum()
        print(f"    {col:<22} dtype={str(dtype):<10} nulls={n_null}")

    # ── 2. Total video count ──────────────────────────────────────────────────
    section("2. Total Video Count")
    total = len(fl)
    ok("Total videos", str(total))

    # ── 3. Per-split counts ───────────────────────────────────────────────────
    section("3. Train / Val / Test Split Counts")
    if "Split" not in fl.columns:
        err("'Split' column not found in FileList.csv")
    else:
        split_counts = fl["Split"].value_counts()
        for split_name, count in split_counts.items():
            pct = 100.0 * count / total
            ok(f"{split_name:<6} set", f"{count:>5} videos  ({pct:.1f}%)")
        missing_split = fl["Split"].isna().sum()
        if missing_split:
            warn("Videos with missing split label", str(missing_split))

    # ── 4. EF statistics ─────────────────────────────────────────────────────
    section("4. Ejection Fraction (EF) Statistics")
    if "EF" not in fl.columns:
        err("'EF' column not found in FileList.csv")
    else:
        ef = fl["EF"].dropna()
        ok("EF minimum",  f"{ef.min():.4f} %")
        ok("EF maximum",  f"{ef.max():.4f} %")
        ok("EF mean",     f"{ef.mean():.4f} %")
        ok("EF std dev",  f"{ef.std():.4f} %")
        ok("EF median",   f"{ef.median():.4f} %")

        # Percentile breakdown
        q25, q75 = ef.quantile(0.25), ef.quantile(0.75)
        ok("EF 25th pct", f"{q25:.4f} %")
        ok("EF 75th pct", f"{q75:.4f} %")

        # Clinical thresholds
        reduced  = (ef < 40).sum()
        mildly   = ((ef >= 40) & (ef < 50)).sum()
        normal   = (ef >= 50).sum()
        print(f"\n  Clinical EF distribution:")
        print(f"    Reduced  (<40 %)  : {reduced:>5}  ({100*reduced/total:.1f}%)")
        print(f"    Mildly   (40-50%) : {mildly:>5}  ({100*mildly/total:.1f}%)")
        print(f"    Normal   (>=50 %) : {normal:>5}  ({100*normal/total:.1f}%)")

    # ── 5. Missing EF labels ──────────────────────────────────────────────────
    section("5. Missing EF Labels")
    if "EF" in fl.columns:
        missing_ef = fl["EF"].isna().sum()
        if missing_ef == 0:
            ok("No missing EF labels")
        else:
            warn("Videos with missing EF", str(missing_ef))
            print(fl[fl["EF"].isna()][["FileName", "Split"]].to_string(index=False))

    # ── 6. Video file existence ───────────────────────────────────────────────
    section("6. Video File Existence Check")
    if not videos_dir.exists():
        err("Videos/ directory not found", str(videos_dir))
    else:
        ok("Videos/ directory found", str(videos_dir))

        # Determine filename column and extension convention
        fname_col = "FileName"
        if fname_col not in fl.columns:
            err(f"'{fname_col}' column not found in FileList.csv")
            return

        # Check if stored filenames include or exclude .avi extension
        sample_name = str(fl[fname_col].iloc[0])
        has_ext = sample_name.lower().endswith(".avi")

        def video_path(name: str) -> pathlib.Path:
            n = str(name)
            if not n.lower().endswith(".avi"):
                n = n + ".avi"
            return videos_dir / n

        # Full existence check
        missing_videos = []
        for name in fl[fname_col]:
            p = video_path(name)
            if not p.exists():
                missing_videos.append(str(name))

        n_missing = len(missing_videos)
        n_found   = total - n_missing
        ok("Video files found",   f"{n_found} / {total}")
        if n_missing > 0:
            warn("Video files missing", str(n_missing))
            # Show up to 10 examples
            for name in missing_videos[:10]:
                print(f"    MISSING: {name}")
            if n_missing > 10:
                print(f"    ... and {n_missing - 10} more")
        else:
            ok("All video files present")

        # ── 7. Readability check (sample) ─────────────────────────────────────
        section("7. Video Readability Check (Sample)")
        sample_size = min(20, n_found)
        readable_names = [n for n in fl[fname_col] if video_path(n).exists()][:sample_size]

        unreadable = []
        for name in readable_names:
            p = video_path(name)
            if not check_video_readable(p):
                unreadable.append(name)

        ok(f"Checked {sample_size} sample videos")
        if unreadable:
            warn("Unreadable videos in sample", str(len(unreadable)))
            for name in unreadable:
                print(f"    UNREADABLE: {name}")
        else:
            ok("All sampled videos are readable")

        # Print metadata for the first readable video
        if readable_names:
            first = video_path(readable_names[0])
            cap = cv2.VideoCapture(str(first))
            w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            nf  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            ok("Sample video details",
               f"{readable_names[0]}  |  {w}x{h} px  |  {fps:.1f} FPS  |  {nf} frames")

    # ── 8. VolumeTracings.csv ─────────────────────────────────────────────────
    section("8. VolumeTracings.csv — Columns and Shape")
    if not tracings_path.exists():
        err("VolumeTracings.csv not found", str(tracings_path))
    else:
        vt = pd.read_csv(tracings_path)
        ok("VolumeTracings.csv loaded", f"shape = {vt.shape}")
        print(f"\n  Columns ({len(vt.columns)}):")
        for col in vt.columns:
            dtype = vt[col].dtype
            n_null = vt[col].isna().sum()
            print(f"    {col:<22} dtype={str(dtype):<10} nulls={n_null}")

        # ── 9. ED / ES frame indices ──────────────────────────────────────────
        section("9. ED and ES Frame Indices")

        # VolumeTracings FileName may include or exclude .avi
        # Normalise to no-extension for matching
        def strip_avi(s: str) -> str:
            return str(s).replace(".avi", "").replace(".AVI", "")

        vt["_name"] = vt["FileName"].apply(strip_avi)

        # Per-video frame index groups
        frames_per_video = (
            vt.groupby("_name")["Frame"]
            .apply(lambda x: sorted(x.unique()))
            .reset_index()
            .rename(columns={"Frame": "frames"})
        )
        frames_per_video["n_frames"] = frames_per_video["frames"].apply(len)

        videos_with_2plus = (frames_per_video["n_frames"] >= 2).sum()
        videos_with_exact2 = (frames_per_video["n_frames"] == 2).sum()
        videos_with_more = (frames_per_video["n_frames"] > 2).sum()

        ok("Unique videos in VolumeTracings", str(len(frames_per_video)))
        ok("Videos with >= 2 traced frames (ED+ES)", str(videos_with_2plus))
        ok("Videos with exactly 2 traced frames", str(videos_with_exact2))
        if videos_with_more:
            ok("Videos with >2 traced frames (multiple cycles)", str(videos_with_more))

        # Show a couple of examples
        print("\n  Example (first 5 videos — frame indices):")
        for _, row in frames_per_video.head(5).iterrows():
            print(f"    {row['_name']:<32} frames={row['frames']}")

        # ── 10. Usable tracings ───────────────────────────────────────────────
        section("10. Videos with Usable Tracings")

        # Normalise FileList FileName for matching
        fl_names = set(fl["FileName"].apply(strip_avi))
        traced_names = set(frames_per_video["_name"])

        in_both = fl_names & traced_names
        in_fl_only = fl_names - traced_names
        in_vt_only = traced_names - fl_names

        ok("Videos in FileList with tracings",   str(len(in_both)))
        if in_fl_only:
            warn("Videos in FileList but NO tracings", str(len(in_fl_only)))
        if in_vt_only:
            warn("Videos in VolumeTracings but NOT in FileList", str(len(in_vt_only)))

        # Usable = present in FileList AND has >= 2 traced frames
        usable = (
            frames_per_video[
                frames_per_video["_name"].isin(fl_names)
                & (frames_per_video["n_frames"] >= 2)
            ]
        )
        ok("Usable videos (FileList + >=2 traced frames)", str(len(usable)))

    # ── Summary ───────────────────────────────────────────────────────────────
    section("Summary")
    print("  Dataset inspection complete.")
    print(f"  Data directory : {data_dir}")
    print(f"  FileList.csv   : {filelist_path}")
    print(f"  VolumeTracings : {tracings_path}")
    print(f"  Videos dir     : {videos_dir}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect the EchoNet-Dynamic dataset.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Example:
              python scripts/inspect_dataset.py
              python scripts/inspect_dataset.py --data-dir data/raw
        """),
    )
    parser.add_argument(
        "--data-dir",
        type=pathlib.Path,
        default=PROJECT_ROOT / "data" / "raw" / "EchoNet-Dynamic",
        help="Path to the directory containing FileList.csv, VolumeTracings.csv, and Videos/",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    inspect(args.data_dir)
