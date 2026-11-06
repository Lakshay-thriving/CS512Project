import pathlib
import pandas as pd
import numpy as np
import pytest

from src.tracings import get_ed_es_indices

# Helper to create a synthetic VolumeTracings CSV in a temporary directory
def _create_tracings_csv(tmp_path, video_name, frame_points):
    """Create a VolumeTracings.csv with given points.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory.
    video_name : str
        Base video name.
    frame_points : dict[int, list[tuple[float, float]]]
        Mapping frame index -> list of (x, y) points defining a polygon.
    """
    rows = []
    for frame, pts in frame_points.items():
        # Create line segments by connecting consecutive points (closed polygon)
        n = len(pts)
        for i in range(n):
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % n]
            rows.append({
                "FileName": f"{video_name}.avi",
                "X1": x1,
                "Y1": y1,
                "X2": x2,
                "Y2": y2,
                "Frame": frame,
            })
    df = pd.DataFrame(rows)
    csv_path = tmp_path / "VolumeTracings.csv"
    df.to_csv(csv_path, index=False)
    return csv_path

@pytest.fixture
def temp_data_dir(tmp_path):
    return tmp_path

def test_area_based_ed_es_identification(temp_data_dir):
    # Square (area 100) for frame 0, smaller square (area 25) for frame 1
    frame_pts = {
        0: [(0, 0), (10, 0), (10, 10), (0, 10)],
        1: [(0, 0), (5, 0), (5, 5), (0, 5)],
    }
    _create_tracings_csv(temp_data_dir, "vid1", frame_pts)
    ed, es, valid = get_ed_es_indices(temp_data_dir, "vid1")
    assert ed == 0
    assert es == 1
    assert valid is True

def test_ambiguous_area_returns_invalid(temp_data_dir):
    # Two identical squares -> ambiguous
    frame_pts = {
        0: [(0, 0), (10, 0), (10, 10), (0, 10)],
        1: [(0, 0), (10, 0), (10, 10), (0, 10)],
    }
    _create_tracings_csv(temp_data_dir, "vid2", frame_pts)
    ed, es, valid = get_ed_es_indices(temp_data_dir, "vid2")
    # Fallback to length heuristic which will also be equal, so valid should be False
    assert valid is False
    # Order should be chronological (0 then 1) as lengths equal
    assert ed == 0
    assert es == 1

def test_missing_tracing_returns_none(temp_data_dir):
    # Create CSV without entries for the requested video
    _create_tracings_csv(temp_data_dir, "other_vid", {0: [(0, 0), (1, 0), (1, 1), (0, 1)]})
    ed, es, valid = get_ed_es_indices(temp_data_dir, "nonexistent")
    assert ed is None and es is None and valid is False
