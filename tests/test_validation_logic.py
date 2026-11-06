import pathlib
import pandas as pd
import numpy as np
import tempfile
import shutil

# Import functions from the validation script
from scripts.validate_ed_es import _points_from_segments, _polygon_from_points, _area_of_polygon, validate_ed_es

def _create_dummy_tracings_csv(tmp_dir: pathlib.Path, video_name: str):
    """Create a minimal VolumeTracings.csv with two frames.
    Frame 0: large square (area 100), Frame 1: smaller square (area 25).
    """
    rows = []
    # Large square (frame 0)
    large = [(0, 0), (10, 0), (10, 10), (0, 10)]
    for i in range(len(large)):
        x1, y1 = large[i]
        x2, y2 = large[(i + 1) % len(large)]
        rows.append({
            "FileName": f"{video_name}.avi",
            "X1": x1,
            "Y1": y1,
            "X2": x2,
            "Y2": y2,
            "Frame": 0,
        })
    # Small square (frame 1)
    small = [(0, 0), (5, 0), (5, 5), (0, 5)]
    for i in range(len(small)):
        x1, y1 = small[i]
        x2, y2 = small[(i + 1) % len(small)]
        rows.append({
            "FileName": f"{video_name}.avi",
            "X1": x1,
            "Y1": y1,
            "X2": x2,
            "Y2": y2,
            "Frame": 1,
        })
    df = pd.DataFrame(rows)
    df.to_csv(tmp_dir / "VolumeTracings.csv", index=False)

def _create_dummy_filelist_csv(tmp_dir: pathlib.Path, video_name: str):
    """Create a minimal FileList.csv – required by the dataset but not used directly in validation."""
    df = pd.DataFrame([
        {
            "FileName": video_name,
            "EF": 0.0,
            "ESV": 0.0,
            "EDV": 0.0,
            "FrameHeight": 112,
            "FrameWidth": 112,
            "FPS": 30,
            "NumberOfFrames": 2,
            "Split": "TRAIN",
        }
    ])
    df.to_csv(tmp_dir / "FileList.csv", index=False)

def test_validation_perfect_match():
    # Setup temporary data directory
    tmp_root = pathlib.Path(tempfile.mkdtemp())
    try:
        data_dir = tmp_root / "data" / "raw" / "EchoNet-Dynamic"
        data_dir.mkdir(parents=True, exist_ok=True)
        video_name = "TESTVID"
        _create_dummy_tracings_csv(data_dir, video_name)
        _create_dummy_filelist_csv(data_dir, video_name)

        # Run validation on this tiny dataset (sample size 1)
        results_df, summary = validate_ed_es(data_dir, sample_size=1, random_seed=0)

        # We expect a single row with perfect agreement and valid prediction
        assert len(results_df) == 1
        row = results_df.iloc[0]
        assert row["VideoID"] == video_name
        # The large square (frame 0) should be ED, small square (frame 1) ES
        assert row["OfficialED"] == 0
        assert row["OfficialES"] == 1
        assert row["PredED"] == 0
        assert row["PredES"] == 1
        assert row["ValidPrediction"] == True
        assert row["CorrectOrder"] == True
        # Summary metrics should reflect perfect match
        assert summary["videos_examined"] == 1
        assert summary["valid_predictions"] == 1
        assert summary["exact_ed_agreement"] == 1
        assert summary["exact_es_agreement"] == 1
        assert summary["within_1_frame"] == 1
        assert summary["mean_ed_error"] == 0.0
        assert summary["mean_es_error"] == 0.0
    finally:
        shutil.rmtree(tmp_root)

def test_missing_tracing_handling():
    # Create a dataset where a video has only one traced frame
    tmp_root = pathlib.Path(tempfile.mkdtemp())
    try:
        data_dir = tmp_root / "data" / "raw" / "EchoNet-Dynamic"
        data_dir.mkdir(parents=True, exist_ok=True)
        video_name = "SINGLEFRAME"
        # Only one frame (frame 0) with a square
        rows = []
        square = [(0, 0), (8, 0), (8, 8), (0, 8)]
        for i in range(len(square)):
            x1, y1 = square[i]
            x2, y2 = square[(i + 1) % len(square)]
            rows.append({
                "FileName": f"{video_name}.avi",
                "X1": x1,
                "Y1": y1,
                "X2": x2,
                "Y2": y2,
                "Frame": 0,
            })
        pd.DataFrame(rows).to_csv(data_dir / "VolumeTracings.csv", index=False)
        _create_dummy_filelist_csv(data_dir, video_name)

        results_df, summary = validate_ed_es(data_dir, sample_size=1, random_seed=0)
        # The video should be skipped because less than 2 valid frames
        assert results_df.empty
        assert summary["videos_examined"] == 0
    finally:
        shutil.rmtree(tmp_root)
