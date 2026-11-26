"""Compare removal, zero fill, repetition and interpolation on paired TEST clips."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torchvision.models.video import r2plus1d_18
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "dynamic-master")]
import echonet
from src.mamba_ef import MambaEF
from src.missing_frames import apply_mask

MODES = ("remove", "zero", "repeat", "interpolate")
PATTERNS = ("random", "block")


def score(y, p, complete):
    y, p, complete = map(np.asarray, (y, p, complete))
    error = p - y
    mse = mean_squared_error(y, p)
    return dict(n=len(y), mae=mean_absolute_error(y, p), mse=mse,
                rmse=np.sqrt(mse), r2=r2_score(y, p),
                mape=100 * np.mean(np.abs(error / y)) if np.all(y != 0) else None,
                pearson=np.corrcoef(y, p)[0, 1], bias=error.mean(),
                prediction_shift=np.abs(p - complete).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "EchoNet-Dynamic")
    parser.add_argument("--baseline", type=Path, default=ROOT / "echonet_ef_full/best.pt")
    parser.add_argument("--mamba", type=Path, default=ROOT / "outputs/mamba_full/best.pt")
    parser.add_argument("--paired-masks", type=Path, default=ROOT / "paired_test/masks.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/input_modes_test")
    parser.add_argument("--ratio", type=float, default=.25)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--limit", type=int, help="Smoke run on the first N TEST videos")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.ratio not in (.1, .25, .5, .75):
        parser.error("--ratio must be 0.1, 0.25, 0.5 or 0.75")
    if args.device == "auto":
        args.device = ("cuda" if torch.cuda.is_available() else
                       "mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)

    masks = {}
    with args.paired_masks.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["pattern"] in PATTERNS and row["ratio"] == args.ratio:
                key = (row["filename"], row["pattern"])
                if key in masks:
                    raise ValueError(f"Duplicate saved TEST mask: {key}")
                mask = torch.zeros(32, dtype=torch.bool)
                mask[row["observed_indices"]] = True
                masks[key] = mask

    baseline_ckpt = torch.load(args.baseline, map_location="cpu", weights_only=False)
    mamba_ckpt = torch.load(args.mamba, map_location="cpu", weights_only=False)
    if baseline_ckpt["frames"] != 32 or baseline_ckpt["period"] != 2:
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
    ds = echonet.datasets.Echo(root=str(args.data), split="test", target_type="EF",
                               length=32, period=2, clips=1, mean=0., std=1.)
    count = min(args.limit, len(ds)) if args.limit else len(ds)
    if len(masks) != 2 * len(ds):
        raise ValueError(f"Expected {2 * len(ds)} masks; found {len(masks)}")
    print(f"TEST videos={count}; removal ratio={args.ratio}; device={device}", flush=True)

    def norm(video, mean, std):
        mean = torch.as_tensor(mean, device=device)[None, :, None, None, None]
        std = torch.as_tensor(std, device=device)[None, :, None, None, None]
        return (video - mean) / std

    (args.output / "config.json").write_text(json.dumps({
        "data": str(args.data), "baseline": str(args.baseline), "mamba": str(args.mamba),
        "paired_masks": str(args.paired_masks), "ratio": args.ratio,
        "patterns": PATTERNS, "modes": MODES, "seed": args.seed,
        "official_test_n": len(ds), "evaluated_n": count,
        "baseline_mean": np.asarray(base_mean).tolist(),
        "baseline_std": np.asarray(base_std).tolist(),
        "mamba_mean": np.asarray(mamba_mean).tolist(),
        "mamba_std": np.asarray(mamba_std).tolist()}, indent=2))
    truth = []
    predictions = {model: {("complete", "complete"): []} |
                   {(pattern, mode): [] for pattern in PATTERNS for mode in MODES}
                   for model in ("baseline", "mamba")}
    with (args.output / "predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["filename", "pattern", "mode", "ratio", "model",
                         "true_ef", "predicted_ef"])
        with torch.inference_mode():
            for i in tqdm(range(count), desc="Input-handling TEST videos", mininterval=5):
                np.random.seed(args.seed + i)
                clip, ef = ds[i]
                name = ds.fnames[i]
                truth.append(float(ef))
                raw = torch.from_numpy(clip).to(device)
                conditions = [("complete", "complete", raw,
                               torch.arange(32, device=device))]
                for pattern in PATTERNS:
                    mask = masks[(name, pattern)]
                    for mode in MODES:
                        prepared, times = apply_mask(raw, mask, mode=mode)
                        conditions.append((pattern, mode, prepared, times))
                for pattern, mode, prepared, times in conditions:
                    video = prepared.unsqueeze(0)
                    outputs = {
                        "baseline": baseline(norm(video, base_mean, base_std)).item(),
                        "mamba": mamba(norm(video, mamba_mean, mamba_std),
                                         times=times[None]).item(),
                    }
                    for model, pred in outputs.items():
                        predictions[model][(pattern, mode)].append(pred)
                        writer.writerow([name, pattern, mode, 0 if pattern == "complete" else args.ratio,
                                         model, float(ef), pred])
                stream.flush()

    rows = []
    for model in predictions:
        complete = predictions[model][("complete", "complete")]
        complete_mae = mean_absolute_error(truth, complete)
        for (pattern, mode), p in predictions[model].items():
            row = score(truth, p, complete)
            row.update(model=model, pattern=pattern, mode=mode,
                       ratio=0 if pattern == "complete" else args.ratio,
                       delta_mae=row["mae"] - complete_mae,
                       relative_delta_mae=(row["mae"] - complete_mae) / complete_mae)
            rows.append(row)
    with (args.output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['model']:8} {row['pattern']:8} {row['mode']:11} "
              f"MAE={row['mae']:.3f} shift={row['prediction_shift']:.3f}", flush=True)
    print(f"Saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
