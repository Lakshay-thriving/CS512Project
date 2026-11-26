"""Parameter count, one-clip inference time, and available GPU memory readings."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import sys
import time

import torch
from torchvision.models.video import r2plus1d_18

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.mamba_ef import MambaEF


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def training_times():
    baseline = []
    with (ROOT / "echonet_ef_full/log.csv").open(newline="") as stream:
        for row in csv.reader(stream):
            try:
                if row[1] in ("train", "val"):
                    baseline.append(float(row[4]))
            except (IndexError, ValueError):
                pass
    with (ROOT / "outputs/mamba_full/metrics.jsonl").open() as stream:
        mamba = [json.loads(line)["seconds"] for line in stream]
    return sum(baseline), sum(mamba), len(mamba)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, default=ROOT / "echonet_ef_full/best.pt")
    parser.add_argument("--mamba", type=Path, default=ROOT / "outputs/mamba_full/best.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/efficiency")
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    if args.device == "auto":
        args.device = ("cuda" if torch.cuda.is_available() else
                       "mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device(args.device)
    device_name = (torch.cuda.get_device_name(0) if device.type == "cuda" else
                   "Apple MPS" if device.type == "mps" else "CPU")
    args.output.mkdir(parents=True, exist_ok=True)
    baseline_time, mamba_time, mamba_epochs = training_times()

    ckpt = torch.load(args.baseline, map_location="cpu", weights_only=False)
    baseline = r2plus1d_18(weights=None)
    baseline.fc = torch.nn.Linear(baseline.fc.in_features, 1)
    baseline.load_state_dict({k.removeprefix("module."): v
                              for k, v in ckpt["state_dict"].items()})
    mckpt = torch.load(args.mamba, map_location="cpu", weights_only=False)
    mamba = MambaEF(pretrained=False,
                    identity_unit_gap=mckpt.get("config", {}).get("identity_unit_gap", False))
    mamba.load_state_dict(mckpt["model"])
    models = (("baseline", baseline, baseline_time, 28),
              ("mamba", mamba, mamba_time, mamba_epochs))
    results = []
    for name, model, train_seconds, epochs in models:
        params = sum(p.numel() for p in model.parameters())
        dropout_layers = sum(isinstance(x, torch.nn.Dropout) for x in model.modules())
        model.to(device).eval()
        video = torch.randn(1, 3, 32, 112, 112, device=device)
        times = torch.arange(32, device=device)[None]
        def forward():
            return model(video) if name == "baseline" else model(video, times=times)
        with torch.inference_mode():
            for _ in range(args.warmup):
                forward()
            sync(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            latency = []
            for _ in range(args.repeats):
                start = time.perf_counter()
                forward()
                sync(device)
                latency.append((time.perf_counter() - start) * 1000)
            if device.type == "cuda":
                memory = torch.cuda.max_memory_allocated() / 2**20
                memory_kind = "CUDA peak allocated MiB (model and one clip)"
                driver_memory = None
            elif device.type == "mps":
                memory = torch.mps.current_allocated_memory() / 2**20
                memory_kind = "MPS current allocated MiB after inference (not peak)"
                driver_memory = torch.mps.driver_allocated_memory() / 2**20
            else:
                memory, memory_kind = None, "CPU; no GPU memory"
                driver_memory = None
        row = dict(model=name, device=str(device), device_name=device_name,
                   torch_version=torch.__version__, parameters=params,
                   training_epochs=epochs, logged_training_hours=train_seconds / 3600,
                   inference_median_ms=statistics.median(latency),
                   inference_mean_ms=statistics.mean(latency),
                   inference_p95_ms=sorted(latency)[int(.95 * (len(latency) - 1))],
                   memory_mib=memory, memory_kind=memory_kind,
                   mps_driver_allocated_mib=driver_memory,
                   dropout_layers=dropout_layers, warmup=args.warmup,
                   repeats=args.repeats, clip_shape="1x3x32x112x112",
                   inference_scope="network forward only; no video decoding or normalization")
        results.append(row)
        print(row, flush=True)
        model.cpu()
        del model, video, times
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "mps":
            torch.mps.empty_cache()
    with (args.output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
