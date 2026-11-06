import pathlib
from typing import Tuple, Optional, Dict, List

import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Tracing utilities for EchoNet‑Dynamic
# ---------------------------------------------------------------------------
# The tracing CSV (VolumeTracings.csv) contains many rows per video. Each row
# is a line segment of the expert LV contour for a particular frame. The
# columns are:
#   FileName   – string identifier (may or may not contain the .avi suffix)
#   X1, Y1, X2, Y2 – end‑points of the line segment (pixel coordinates)
#   Frame      – integer frame index within the video
#
# For each video we need to decide which of the two distinct frames corresponds
# to End‑Diastole (ED) and which to End‑Systole (ES). The official dataset does
# not label frames as ED/ES; they are simply the two frames for which expert
# tracings were provided. Our heuristic now builds a polygon from **all** points
# belonging to a frame, sorts them by angle around the centroid, and computes the
# area with the shoelace formula. The larger area is taken as ED, the smaller as
# ES. If the area cannot be computed (e.g., fewer than three unique points) or
# the relative difference is ≤1 % we mark the mapping as invalid rather than
# falling back to any ordering heuristic.
# ---------------------------------------------------------------------------

def _points_from_segments(df: pd.DataFrame) -> np.ndarray:
    """Collect all unique points from line‑segment endpoints.

    Parameters
    ----------
    df: pd.DataFrame
        Rows for a single video/frame.

    Returns
    -------
    np.ndarray
        Array of shape (N, 2) containing unique (x, y) points as floats.
    """
    pts = np.concatenate([
        df[["X1", "Y1"]].values,
        df[["X2", "Y2"]].values,
    ])
    # Remove duplicate points (within a tolerance) and keep as float32
    uniq = np.unique(np.round(pts, 3), axis=0)
    return uniq.astype(np.float32)


def _polygon_from_points(points: np.ndarray) -> Optional[np.ndarray]:
    """Create a closed polygon by sorting points around their centroid.

    This simple strategy works for the mostly convex LV contours in EchoNet‑Dynamic.
    If fewer than three points are available we cannot form a polygon.
    """
    if points.shape[0] < 3:
        return None
    centroid = points.mean(axis=0)
    # Compute angle of each point relative to centroid
    angles = np.arctan2(points[:, 1] - centroid[1], points[:, 0] - centroid[0])
    sorted_idx = np.argsort(angles)
    sorted_pts = points[sorted_idx]
    # Ensure the polygon is closed by appending the first point at the end
    closed = np.vstack([sorted_pts, sorted_pts[0]])
    return closed


def _area_of_polygon(poly: np.ndarray) -> float:
    """Calculate polygon area using the shoelace formula.

    ``poly`` must be an (N+1, 2) array where the last point repeats the first.
    """
    x = poly[:, 0]
    y = poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def get_ed_es_indices(
    data_dir: pathlib.Path, video_name: str
) -> Tuple[Optional[int], Optional[int], bool]:
    """Return ED and ES frame indices for a given video using polygon area.

    Parameters
    ----------
    data_dir : pathlib.Path
        Directory containing ``VolumeTracings.csv``.
    video_name : str
        Video identifier without the ``.avi`` suffix.

    Returns
    -------
    Tuple[Optional[int], Optional[int], bool]
        (ed_frame, es_frame, is_valid). ``is_valid`` is ``True`` only when the
        area heuristic yields a clear distinction (relative difference > 1 %).
    """
    tracing_path = data_dir / "VolumeTracings.csv"
    if not tracing_path.is_file():
        raise FileNotFoundError(f"VolumeTracings.csv not found at {tracing_path}")

    vt = pd.read_csv(tracing_path)
    vt["_norm"] = vt["FileName"].astype(str).str.replace(".avi", "", case=False)
    vid_rows = vt[vt["_norm"] == video_name]
    if vid_rows.empty:
        return None, None, False

    frame_areas: Dict[int, float] = {}
    for frame, grp in vid_rows.groupby("Frame"):
        pts = _points_from_segments(grp)
        poly = _polygon_from_points(pts)
        if poly is None:
            continue
        area = _area_of_polygon(poly)
        frame_areas[int(frame)] = float(area)

    if len(frame_areas) >= 2:
        # Sort frames by decreasing area – larger area = ED
        sorted_frames = sorted(frame_areas.items(), key=lambda kv: kv[1], reverse=True)
        ed_frame, area_ed = sorted_frames[0]
        es_frame, area_es = sorted_frames[1]
        # Validate that the areas differ by more than 1 %
        if area_es == 0:
            is_valid = False
        else:
            rel_diff = (area_ed - area_es) / area_es
            is_valid = rel_diff > 0.01
        return ed_frame, es_frame, is_valid
    return None, None, False


def verify_mapping(data_dir: pathlib.Path, sample_videos: List[str]) -> List[Tuple[str, Optional[int], Optional[int], bool]]:
    """Run ``get_ed_es_indices`` on a list of videos and return the results.

    This helper is convenient for quick sanity‑checking from the command line.
    """
    results = []
    for vid in sample_videos:
        ed, es, ok = get_ed_es_indices(data_dir, vid)
        results.append((vid, ed, es, ok))
    return results

# ---------------------------------------------------------------------------
# Simple CLI for quick verification
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse, random
    parser = argparse.ArgumentParser(description="Verify ED/ES frame mapping for EchoNet‑Dynamic.")
    parser.add_argument(
        "--data-dir",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parents[1] / "data" / "raw" / "EchoNet-Dynamic",
        help="Root directory containing VolumeTracings.csv",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=5,
        help="Number of random videos to inspect",
    )
    args = parser.parse_args()

    vt = pd.read_csv(args.data_dir / "VolumeTracings.csv")
    vt["_norm"] = vt["FileName"].astype(str).str.replace('.avi', '', case=False)
    unique_names = vt["_norm"].unique().tolist()
    chosen = random.sample(unique_names, min(args.samples, len(unique_names)))
    for name in chosen:
        ed, es, ok = get_ed_es_indices(args.data_dir, name)
        # Compute areas for reporting
        areas = {}
        for frame, grp in vt[vt["_norm"] == name].groupby("Frame"):
            pts = _points_from_segments(grp)
            poly = _polygon_from_points(pts)
            if poly is not None:
                areas[int(frame)] = _area_of_polygon(poly)
        area_str = ", ".join([f"{f}={areas.get(f, float('nan')):.2f}" for f in sorted(areas)])
        print(f"{name}: ED={ed}, ES={es}, valid={ok}, areas: {area_str}")
