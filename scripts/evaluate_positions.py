"""Paired EF TEST evaluation with eight-frame blocks around cardiac phases."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torchvision.models.video import r2plus1d_18
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "dynamic-master")]
import echonet
from src.mamba_ef import MambaEF
from src.missing_frames import make_mask
from src.tracings import _area_of_polygon, _points_from_segments, _polygon_from_points

LENGTH, PERIOD, MISSING = 32, 2, 8
CONDITIONS = ("complete", "random", "block", "ed", "es", "systole", "diastole")


def trace_phases(data, filenames):
    """Infer ED/ES from the two traced LV areas, without rereading the CSV per video."""
    areas = defaultdict(list)
    tracings = pd.read_csv(data / "VolumeTracings.csv")
    tracings = tracings[tracings["FileName"].isin(filenames)]
    for (name, frame), rows in tracings.groupby(["FileName", "Frame"], sort=False):
        polygon = _polygon_from_points(_points_from_segments(rows))
        if polygon is not None:
            areas[Path(name).stem].append((int(frame), _area_of_polygon(polygon)))
    phases = {}
    for name, values in areas.items():
        if len(values) != 2:
            continue
        (ed, large), (es, small) = sorted(values, key=lambda x: x[1], reverse=True)
        if small > 0 and (large - small) / small > .01:
            phases[name] = (ed, es)
    return phases


def select_clips(data, filenames, phases):
    """Use one clip per video with a fair 8-frame interior and post-ES block."""
    metadata = pd.read_csv(data / "FileList.csv").set_index("FileName")
    selected, excluded = [], Counter()
    for filename in filenames:
        name = Path(filename).stem
        if name not in phases:
            excluded["missing_or_ambiguous_traces"] += 1
            continue
        ed, es = phases[name]
        if ed >= es:
            excluded["ED_not_before_ES"] += 1
            continue
        frames = int(metadata.loc[name, "NumberOfFrames"])
        if frames < LENGTH * PERIOD:
            excluded["video_shorter_than_64_frames"] += 1
            continue
        candidates = []
        for start in range(frames - LENGTH * PERIOD + 1):
            if start % PERIOD != es % PERIOD:
                continue  # ES maps to an exact sampled frame.
            ed_clip = int(np.rint((ed - start) / PERIOD))
            es_clip = (es - start) // PERIOD
            if 4 <= ed_clip < es_clip <= 23 and es_clip - ed_clip >= MISSING + 1:
                candidates.append((start, ed_clip, es_clip))
        if not candidates:
            excluded["cannot_fit_all_four_8_frame_blocks"] += 1
            continue
        start, ed_clip, es_clip = min(
            candidates, key=lambda x: (abs(x[1] - 6) + abs(x[2] - 18), x[0]))
        selected.append(dict(filename=filename, start=start, ed_raw=ed, es_raw=es,
                             ed_clip=ed_clip, es_clip=es_clip))
    return selected, excluded


def centered_block(center, low=0, high=LENGTH - MISSING):
    start = max(low, min(high, round(center) - MISSING // 2))
    mask = torch.ones(LENGTH, dtype=torch.bool)
    mask[start:start + MISSING] = False
    return mask


def masks_for(ed, es, seed):
    """Systole/diastole blocks stay strictly between/after the traced phases."""
    return {
        "complete": torch.ones(LENGTH, dtype=torch.bool),
        "random": make_mask(LENGTH, .25, "random", seed),
        "block": make_mask(LENGTH, .25, "block", seed + 10000),
        "ed": centered_block(ed),
        "es": centered_block(es),
        "systole": centered_block((ed + es) / 2, ed + 1, es - MISSING),
        "diastole": centered_block((es + LENGTH - 1) / 2, es + 1, LENGTH - MISSING),
    }


def metrics(truth, predictions, complete):
    y, p, c = map(np.asarray, (truth, predictions, complete))
    error = p - y
    mse = mean_squared_error(y, p)
    return dict(n=len(y), mae=mean_absolute_error(y, p), mse=mse,
                rmse=np.sqrt(mse), r2=r2_score(y, p),
                mape=100 * np.mean(np.abs(error / y)) if np.all(y != 0) else None,
                pearson=np.corrcoef(y, p)[0, 1], bias=error.mean(),
                prediction_shift=np.abs(p - c).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "EchoNet-Dynamic")
    parser.add_argument("--baseline", type=Path, default=ROOT / "echonet_ef_full/best.pt")
    parser.add_argument("--mamba", type=Path, default=ROOT / "outputs/mamba_full/best.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/position_test")
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--limit", type=int, help="Smoke run on the first N eligible videos")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.device == "auto":
        args.device = ("cuda" if torch.cuda.is_available() else
                       "mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)

    ds = echonet.datasets.Echo(root=str(args.data), split="test", target_type="EF",
                               length=LENGTH, period=PERIOD, clips=1)
    phases = trace_phases(args.data, set(ds.fnames))
    selected, excluded = select_clips(args.data, ds.fnames, phases)
    eligible_total = len(selected)
    if args.limit is not None:
        selected = selected[:args.limit]
    if not selected:
        raise RuntimeError("No eligible TEST videos with phase-aligned clips")
    print(f"Official TEST={len(ds)}; eligible={eligible_total}; evaluating={len(selected)}; "
          f"excluded={dict(excluded)}; device={device}", flush=True)

    baseline_ckpt = torch.load(args.baseline, map_location="cpu", weights_only=False)
    mamba_ckpt = torch.load(args.mamba, map_location="cpu", weights_only=False)
    if baseline_ckpt["frames"] != LENGTH or baseline_ckpt["period"] != PERIOD:
        raise ValueError("Expected 32-frame, stride-2 baseline")
    torch.manual_seed(0)
    baseline = r2plus1d_18(weights=None)
    baseline.fc = torch.nn.Linear(baseline.fc.in_features, 1)
    baseline.load_state_dict({k.removeprefix("module."): v
                              for k, v in baseline_ckpt["state_dict"].items()})
    baseline.to(device).eval()
    np.random.seed(0)
    base_mean, base_std = echonet.utils.get_mean_and_std(
        echonet.datasets.Echo(root=str(args.data), split="train"))
    mamba = MambaEF(pretrained=False,
                    identity_unit_gap=mamba_ckpt.get("config", {}).get("identity_unit_gap", False))
    mamba.load_state_dict(mamba_ckpt["model"])
    mamba.to(device).eval()
    mamba_mean, mamba_std = mamba_ckpt["mean"], mamba_ckpt["std"]

    def normalize(video, mean, std):
        mean = torch.as_tensor(mean, device=device)[None, :, None, None, None]
        std = torch.as_tensor(std, device=device)[None, :, None, None, None]
        return (video - mean) / std

    (args.output / "config.json").write_text(json.dumps({
        "data": str(args.data), "baseline": str(args.baseline), "mamba": str(args.mamba),
        "device": str(device), "seed": args.seed, "limit": args.limit,
        "official_test_n": len(ds), "eligible_total": eligible_total,
        "evaluated_n": len(selected), "excluded": dict(excluded),
        "missing_frames": MISSING, "clip_length": LENGTH, "stride": PERIOD,
        "phase_rule": "ED/ES from traced LV area; exact ES sample; ED within 1 raw frame",
        "systole_rule": "8-frame block strictly between ED and ES",
        "diastole_rule": "8-frame block strictly after ES, toward clip end",
        "baseline_mean": np.asarray(base_mean).tolist(),
        "baseline_std": np.asarray(base_std).tolist(),
        "mamba_mean": np.asarray(mamba_mean).tolist(),
        "mamba_std": np.asarray(mamba_std).tolist()}, indent=2))

    with (args.output / "selection.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=selected[0].keys())
        writer.writeheader()
        writer.writerows(selected)

    truth, predictions = [], {m: {c: [] for c in CONDITIONS}
                             for m in ("baseline", "mamba")}
    with (args.output / "predictions.csv").open("w", newline="") as pred_file, \
         (args.output / "masks.jsonl").open("w") as mask_file:
        writer = csv.writer(pred_file)
        writer.writerow(["filename", "clip_start", "ed_raw", "es_raw", "ed_clip",
                         "es_clip", "condition", "model", "true_ef", "predicted_ef"])
        with torch.inference_mode():
            for i, sample in enumerate(tqdm(selected, desc="Position TEST videos", mininterval=5)):
                name = sample["filename"]
                raw = echonet.utils.loadvideo(str(args.data / "Videos" / name)).astype(np.float32)
                indices = sample["start"] + PERIOD * np.arange(LENGTH)
                if indices[-1] >= raw.shape[1]:
                    raise ValueError(f"Video shorter than FileList metadata: {name}")
                clip = torch.from_numpy(raw[:, indices]).unsqueeze(0).to(device)
                ef = float(ds.outcome[ds.fnames.index(name)][ds.header.index("EF")])
                truth.append(ef)
                for condition, mask in masks_for(sample["ed_clip"], sample["es_clip"],
                                                  args.seed + i).items():
                    observed = mask.nonzero().flatten().to(device)
                    missing = clip.index_select(2, observed)
                    mask_file.write(json.dumps(dict(filename=name, clip_start=sample["start"],
                                                    condition=condition,
                                                    observed_indices=observed.cpu().tolist())) + "\n")
                    outputs = {
                        "baseline": baseline(normalize(missing, base_mean, base_std)).item(),
                        "mamba": mamba(normalize(missing, mamba_mean, mamba_std),
                                         times=observed[None]).item(),
                    }
                    for model, pred in outputs.items():
                        predictions[model][condition].append(pred)
                        writer.writerow([name, sample["start"], sample["ed_raw"],
                                         sample["es_raw"], sample["ed_clip"], sample["es_clip"],
                                         condition, model, ef, pred])
                pred_file.flush()
                mask_file.flush()

    rows = []
    for model in predictions:
        complete = predictions[model]["complete"]
        complete_mae = mean_absolute_error(truth, complete)
        for condition in CONDITIONS:
            row = metrics(truth, predictions[model][condition], complete)
            row.update(model=model, condition=condition,
                       delta_mae=row["mae"] - complete_mae,
                       relative_delta_mae=(row["mae"] - complete_mae) / complete_mae)
            rows.append(row)
    with (args.output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['model']:8} {row['condition']:9} n={row['n']} "
              f"MAE={row['mae']:.3f} bias={row['bias']:+.3f} "
              f"delta={row['delta_mae']:+.3f}", flush=True)
    print(f"Saved results to {args.output}", flush=True)


if __name__ == "__main__":
    main()
