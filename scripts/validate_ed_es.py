import pathlib
import random
import pandas as pd
import numpy as np
from typing import List, Tuple, Dict

# Import the ED/ES inference function from our package
import sys, pathlib
sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))
from src.tracings import get_ed_es_indices


def _points_from_segments(df: pd.DataFrame) -> np.ndarray:
    """Collect unique (x, y) points from line‑segment endpoints.

    Parameters
    ----------
    df: pd.DataFrame
        Rows for a single video/frame.
    """
    pts = np.concatenate([
        df[["X1", "Y1"]].values,
        df[["X2", "Y2"]].values,
    ])
    uniq = np.unique(np.round(pts, 3), axis=0)
    return uniq.astype(np.float32)


def _polygon_from_points(points: np.ndarray) -> np.ndarray | None:
    """Create a closed polygon by sorting points around their centroid.

    Returns None if fewer than three points are available.
    """
    if points.shape[0] < 3:
        return None
    centroid = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - centroid[1], points[:, 0] - centroid[0])
    sorted_idx = np.argsort(angles)
    sorted_pts = points[sorted_idx]
    # Close the polygon by repeating the first point at the end
    return np.vstack([sorted_pts, sorted_pts[0]])


def _area_of_polygon(poly: np.ndarray) -> float:
    """Shoelace formula to compute polygon area."""
    x = poly[:, 0]
    y = poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _official_frame_areas(vt: pd.DataFrame, video_name: str) -> Dict[int, float]:
    """Compute LV cavity area for each annotated frame of a video.

    This mirrors the geometry used by ``get_ed_es_indices``.
    """
    vid_rows = vt[vt["_norm"] == video_name]
    areas: Dict[int, float] = {}
    for frame, grp in vid_rows.groupby("Frame"):
        pts = _points_from_segments(grp)
        poly = _polygon_from_points(pts)
        if poly is not None:
            areas[int(frame)] = _area_of_polygon(poly)
    return areas


def validate_ed_es(
    data_dir: pathlib.Path,
    sample_size: int = 100,
    random_seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Validate our ED/ES inference against the official tracing frames.

    Returns a DataFrame with per‑video results and a dictionary of aggregated
    statistics.
    """
    vt_path = data_dir / "VolumeTracings.csv"
    vt = pd.read_csv(vt_path)
    vt["_norm"] = vt["FileName"].astype(str).str.replace(".avi", "", case=False)

    unique_videos = vt["_norm"].unique().tolist()
    rng = np.random.default_rng(random_seed)
    sampled = rng.choice(unique_videos, size=min(sample_size, len(unique_videos)), replace=False)

    rows = []
    for vid in sampled:
        # official areas and ordering
        official_areas = _official_frame_areas(vt, vid)
        if len(official_areas) < 2:
            continue  # skip videos without two valid traced frames
        sorted_official = sorted(official_areas.items(), key=lambda kv: kv[1], reverse=True)
        official_ed, official_es = sorted_official[0][0], sorted_official[1][0]

        pred_ed, pred_es, is_valid = get_ed_es_indices(data_dir, vid)
        ed_err = abs(pred_ed - official_ed) if pred_ed is not None else np.nan
        es_err = abs(pred_es - official_es) if pred_es is not None else np.nan
        correct_order = (
            pred_ed is not None and pred_es is not None
            and pred_ed == official_ed and pred_es == official_es
        ) if is_valid else False
        rows.append({
            "VideoID": vid,
            "OfficialED": official_ed,
            "PredED": pred_ed,
            "OfficialES": official_es,
            "PredES": pred_es,
            "EDAbsError": ed_err,
            "ESAbsError": es_err,
            "ValidPrediction": is_valid,
            "CorrectOrder": correct_order,
        })
    _columns = [
        "VideoID", "OfficialED", "PredED", "OfficialES", "PredES",
        "EDAbsError", "ESAbsError", "ValidPrediction", "CorrectOrder",
    ]
    results_df = pd.DataFrame(rows, columns=_columns) if rows else pd.DataFrame(columns=_columns)

    total = len(results_df)
    if total == 0:
        valid = 0
        exact_ed = 0
        exact_es = 0
        within1 = 0
        within2 = 0
        within5 = 0
        mean_ed_err = float("nan")
        mean_es_err = float("nan")
    else:
        valid = results_df["ValidPrediction"].sum()
        exact_ed = (results_df["PredED"] == results_df["OfficialED"]).sum()
        exact_es = (results_df["PredES"] == results_df["OfficialES"]).sum()
        within1 = ((results_df["EDAbsError"] <= 1) & (results_df["ESAbsError"] <= 1)).sum()
        within2 = ((results_df["EDAbsError"] <= 2) & (results_df["ESAbsError"] <= 2)).sum()
        within5 = ((results_df["EDAbsError"] <= 5) & (results_df["ESAbsError"] <= 5)).sum()
        mean_ed_err = results_df["EDAbsError"].mean()
        mean_es_err = results_df["ESAbsError"].mean()
    summary = {
        "videos_examined": total,
        "valid_predictions": int(valid),
        "invalid_predictions": int(total - valid),
        "exact_ed_agreement": int(exact_ed),
        "exact_es_agreement": int(exact_es),
        "within_1_frame": int(within1),
        "within_2_frames": int(within2),
        "within_5_frames": int(within5),
        "mean_ed_error": float(mean_ed_err),
        "mean_es_error": float(mean_es_err),
    }
    return results_df, summary


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Validate ED/ES frame identification.")
    parser.add_argument(
        "--data-dir",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parents[2] / "data" / "raw" / "EchoNet-Dynamic",
        help="Root directory containing VolumeTracings.csv",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=100,
        help="Number of videos to sample for validation",
    )
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parents[1] / "outputs",
        help="Directory where CSV and summary will be written",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_df, summary = validate_ed_es(args.data_dir, sample_size=args.samples)
    csv_path = args.output_dir / "ed_es_validation.csv"
    txt_path = args.output_dir / "ed_es_validation_summary.txt"
    results_df.to_csv(csv_path, index=False)
    with open(txt_path, "w") as f:
        for k, v in summary.items():
            f.write(f"{k}: {v}\n")
    print(f"Validation completed. CSV saved to {csv_path}, summary to {txt_path}")
    print("Summary:")
    for k, v in summary.items():
        print(f"{k}: {v}")

if __name__ == "__main__":
    main()
