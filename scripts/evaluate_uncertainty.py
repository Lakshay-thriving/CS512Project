"""MC-dropout EF uncertainty for the original Mamba model on paired TEST clips."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "dynamic-master")]
import echonet
from src.mamba_ef import MambaEF

RATIOS = (0., .1, .25, .5, .75)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "EchoNet-Dynamic")
    parser.add_argument("--mamba", type=Path, default=ROOT / "outputs/mamba_full/best.pt")
    parser.add_argument("--paired-masks", type=Path, default=ROOT / "paired_test/masks.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/uncertainty_test")
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--videos", type=int, default=128)
    parser.add_argument("--passes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.videos < 2 or args.passes < 2:
        parser.error("Need at least 2 videos and 2 dropout passes")
    if args.device == "auto":
        args.device = ("cuda" if torch.cuda.is_available() else
                       "mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    masks = {}
    with args.paired_masks.open() as stream:
        for line in stream:
            row = json.loads(line)
            masks[(row["filename"], row["pattern"], row["ratio"])] = row["observed_indices"]
    ds = echonet.datasets.Echo(root=str(args.data), split="test", target_type="EF",
                               length=32, period=2, clips=1, mean=0., std=1.)
    indices = sorted(np.random.default_rng(args.seed).choice(
        len(ds), size=min(args.videos, len(ds)), replace=False).tolist())
    ckpt = torch.load(args.mamba, map_location="cpu", weights_only=False)
    model = MambaEF(pretrained=False,
                    identity_unit_gap=ckpt.get("config", {}).get("identity_unit_gap", False))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    model.head[1].train()  # The head's trained Dropout(0.2); everything else stays in eval.
    mean = torch.as_tensor(ckpt["mean"], device=device)[None, :, None, None, None]
    std = torch.as_tensor(ckpt["std"], device=device)[None, :, None, None, None]
    torch.manual_seed(args.seed)
    pooled = []

    def capture(_module, inputs):
        pooled.append(inputs[0].detach())

    hook = model.head[0].register_forward_pre_hook(capture)
    (args.output / "config.json").write_text(json.dumps({
        "model": str(args.mamba), "paired_masks": str(args.paired_masks),
        "official_test_n": len(ds), "sample_n": len(indices), "seed": args.seed,
        "passes": args.passes, "device": str(device),
        "method": f"{args.passes}-pass MC dropout at the trained regression head; deterministic encoder and state-space blocks",
        "baseline_dropout": "R(2+1)D-18 baseline has no dropout layer; MC dropout is inapplicable"
    }, indent=2))
    conditions = [("complete", 0.)] + [(p, r) for p in ("random", "block")
                                     for r in RATIOS[1:]]
    with (args.output / "predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["filename", "pattern", "ratio", "true_ef", "mc_mean",
                         "mc_std", "absolute_error"])
        with torch.inference_mode():
            for i in tqdm(indices, desc="MC-dropout TEST videos", mininterval=5):
                np.random.seed(42 + i)  # Same clip as the original paired TEST run.
                clip, ef = ds[i]
                filename = ds.fnames[i]
                raw = torch.from_numpy(clip).unsqueeze(0).to(device)
                for pattern, ratio in conditions:
                    observed = (list(range(32)) if ratio == 0 else
                                masks[(filename, pattern, ratio)])
                    times = torch.as_tensor(observed, device=device)
                    video = (raw.index_select(2, times) - mean) / std
                    pooled.clear()
                    model(video, times=times[None])
                    if len(pooled) != 1:
                        raise RuntimeError("Could not capture regression-head input")
                    features = pooled[0]
                    samples = torch.cat([model.head(features) for _ in range(args.passes)])
                    values = samples.cpu().numpy()
                    mc_mean, mc_std = float(values.mean()), float(values.std(ddof=1))
                    writer.writerow([filename, pattern, ratio, float(ef), mc_mean,
                                     mc_std, abs(mc_mean - float(ef))])
                stream.flush()
    hook.remove()
    import pandas as pd
    df = pd.read_csv(args.output / "predictions.csv")
    rows = []
    for (pattern, ratio), group in df.groupby(["pattern", "ratio"], sort=False):
        rows.append(dict(pattern=pattern, ratio=ratio, n=len(group),
                         mean_mc_std=group.mc_std.mean(), median_mc_std=group.mc_std.median(),
                         mean_absolute_error=group.absolute_error.mean(),
                         std_error_correlation=group.mc_std.corr(group.absolute_error)))
    pd.DataFrame(rows).to_csv(args.output / "metrics.csv", index=False)
    for row in rows:
        print(f"{row['pattern']:8} {row['ratio']:.2f} n={row['n']} "
              f"mean MC std={row['mean_mc_std']:.3f} EF points", flush=True)
    print(f"Saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
