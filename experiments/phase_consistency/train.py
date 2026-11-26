"""Paired, phase-aware consistency training for EchoNet EF.

Run with --consistency-weight 0 for the matched training ablation.
Only TRAIN tracings enter the training loss; VAL selects the checkpoint.
"""
import argparse
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
if not (ROOT / "src" / "mamba_ef.py").is_file():
    # Permit local development before the bundle is populated.
    ROOT = ROOT.parent.parent
if not (ROOT / "src" / "mamba_ef.py").is_file():
    raise FileNotFoundError("Place phase_consistency/ directly inside the project root")
sys.path[:0] = [str(ROOT), str(ROOT / "dynamic-master")]
import echonet
from src.mamba_ef import MambaEF
from src.missing_frames import make_mask
from src.tracings import _area_of_polygon, _points_from_segments, _polygon_from_points
from scripts.train_mamba import Clips, save_atomic

LENGTH, PERIOD = 32, 2


def traced_phases(csv_path, filenames):
    """Map TRAIN video names to traced ED/ES raw-frame numbers by LV area."""
    rows = pd.read_csv(csv_path)
    rows = rows[rows.FileName.isin(filenames)]
    areas = {}
    for (name, frame), group in rows.groupby(["FileName", "Frame"], sort=False):
        polygon = _polygon_from_points(_points_from_segments(group))
        if polygon is not None:
            areas.setdefault(name, []).append((int(frame), _area_of_polygon(polygon)))
    phases = {}
    for name, values in areas.items():
        if len(values) != 2:
            continue
        (ed, large), (es, small) = sorted(values, key=lambda pair: pair[1], reverse=True)
        if small > 0 and (large - small) / small > .01:
            phases[name] = (ed, es)
    return phases


def phase_consistency_weight(start, mask, ed_es):
    """Skip agreement pressure if a traced ED or ES sample was removed.

    Other cardiac cycles may still be visible, so this is an annotation-based
    guard, not a claim that the clip has become uninformative.
    """
    if ed_es is None:
        return 1.0, False
    critical_removed = False
    for frame in ed_es:
        position = round((frame - start) / PERIOD)
        if (0 <= position < LENGTH and
                abs(frame - (start + PERIOD * position)) <= PERIOD // 2 and
                not bool(mask[position])):
            critical_removed = True
            break
    return (0.0 if critical_removed else 1.0), critical_removed


class PairedClips(Dataset):
    def __init__(self, base, data_dir, phases, seed, limit=None):
        self.base, self.data_dir, self.phases, self.seed, self.epoch = (
            base, Path(data_dir), phases, seed, 0)
        self.indices = np.random.default_rng(seed).permutation(len(base))
        if limit is not None:
            self.indices = self.indices[:limit]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        index = int(self.indices[i])
        filename = self.base.fnames[index]
        rng = np.random.default_rng((self.seed + self.epoch * 100003 + i) % (2**32))
        raw = echonet.utils.loadvideo(str(self.data_dir / "Videos" / filename)).astype(np.float32)
        mean = np.asarray(self.base.mean)
        std = np.asarray(self.base.std)
        if mean.ndim:
            mean = mean.reshape(3, 1, 1, 1)
        if std.ndim:
            std = std.reshape(3, 1, 1, 1)
        raw = ((raw - mean) / std).astype(np.float32)
        if raw.shape[1] < LENGTH * PERIOD:
            # The official loader pads with zero *after* normalization.
            raw = np.pad(raw, ((0, 0), (0, LENGTH * PERIOD - raw.shape[1]),
                               (0, 0), (0, 0)))
        start = int(rng.integers(raw.shape[1] - (LENGTH - 1) * PERIOD))
        clip = raw[:, start + PERIOD * np.arange(LENGTH)].copy()
        # Match the official train split's spatial crop augmentation.
        pad = self.base.pad or 0
        if pad:
            clip = np.pad(clip, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
            top, left = rng.integers(0, 2 * pad, size=2)
            clip = clip[:, :, top:top + raw.shape[2], left:left + raw.shape[3]].copy()
        ratio = float(rng.choice([.1, .25, .5, .75]))
        pattern = str(rng.choice(["random", "block"]))
        mask = make_mask(LENGTH, ratio, pattern, int(rng.integers(2**32)))
        weight, critical_removed = phase_consistency_weight(
            start, mask, self.phases.get(filename))
        ef = float(self.base.outcome[index][self.base.header.index("EF")])
        return (torch.from_numpy(clip), torch.tensor(ef, dtype=torch.float32),
                mask, torch.tensor(weight), torch.tensor(critical_removed))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "EchoNet-Dynamic")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/phase_consistency")
    parser.add_argument("--device", choices=["cuda", "mps", "cpu"], default="cuda")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--consistency-weight", type=float, default=.25)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--min-epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--val-limit", type=int)
    parser.add_argument("--init-checkpoint", type=Path,
                        help="Optional existing Mamba best.pt for a fine-tuning run")
    parser.add_argument("--random-encoder", action="store_true")
    args = parser.parse_args()
    if args.consistency_weight < 0:
        parser.error("--consistency-weight must be nonnegative")
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("epochs/batch size must be positive and workers nonnegative")
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    args.output.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config = {k: str(v) if isinstance(v, Path) else v for k, v in config.items()}
    latest = args.output / "latest.pt"
    checkpoint = (torch.load(latest, map_location="cpu", weights_only=False)
                  if latest.exists() else None)
    if checkpoint is not None:
        for key in ("data", "seed", "batch_size", "train_limit", "val_limit",
                    "consistency_weight", "init_checkpoint", "random_encoder", "lr"):
            if checkpoint["config"].get(key) != config[key]:
                raise ValueError(f"Resume setting differs: {key}")
        if checkpoint.get("early_stopped"):
            print("Already early-stopped; evaluate best.pt", flush=True)
            return
    if checkpoint is None and args.init_checkpoint is not None:
        initial = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        mean, std = initial["mean"], initial["std"]
    elif checkpoint is not None:
        mean, std = checkpoint["mean"], checkpoint["std"]
    else:
        mean, std = echonet.utils.get_mean_and_std(
            echonet.datasets.Echo(root=str(args.data), split="train"))
    train_base = echonet.datasets.Echo(root=str(args.data), split="train", target_type="EF",
                                      mean=mean, std=std, length=LENGTH, period=PERIOD, pad=12)
    val_base = echonet.datasets.Echo(root=str(args.data), split="val", target_type="EF",
                                    mean=mean, std=std, length=LENGTH, period=PERIOD)
    phases = traced_phases(args.data / "VolumeTracings.csv", set(train_base.fnames))
    train = PairedClips(train_base, args.data, phases, args.seed, args.train_limit)
    val = Clips(val_base, args.seed, args.val_limit)
    model = MambaEF(pretrained=checkpoint is None and args.init_checkpoint is None
                    and not args.random_encoder).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=.1)
    start, best, stale = 0, float("inf"), 0
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start, best, stale = checkpoint["epoch"], checkpoint["best_score"], checkpoint["stale"]
        torch.set_rng_state(checkpoint["torch_rng"])
        np.random.set_state(checkpoint["numpy_rng"])
        random.setstate(checkpoint["python_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
    elif args.init_checkpoint is not None:
        model.load_state_dict(initial["model"])
    (args.output / "config.json").write_text(json.dumps(config, indent=2))
    print(f"Device={device}; train={len(train)}; val={len(val)}; traced TRAIN={len(phases)}; "
          f"completed epochs={start}", flush=True)
    run_start = time.monotonic()
    for epoch in range(start, args.epochs):
        epoch_start = time.monotonic()
        train.epoch = epoch
        model.train()
        loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                            num_workers=args.workers, pin_memory=device.type == "cuda",
                            generator=torch.Generator().manual_seed(args.seed + epoch))
        train_sum = dict(clean_mse=0., missing_mse=0., consistency_mse=0.,
                         critical_removed=0, n=0)
        for video, target, mask, weight, critical in tqdm(
                loader, desc=f"Epoch {epoch + 1}/{args.epochs} train", mininterval=10):
            video, target, mask = video.to(device), target.to(device), mask.to(device)
            weight = weight.to(device)
            complete_pred = model(video)
            missing_pred = model(video, mask)
            clean_error = (complete_pred - target).square()
            missing_error = (missing_pred - target).square()
            consistency = (missing_pred - complete_pred.detach()).square()
            # Each clip contributes both supervised views. Traced ED/ES loss is
            # guarded only for the consistency term, never for EF supervision.
            loss = (.5 * (clean_error + missing_error)
                    + args.consistency_weight * weight * consistency).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss; prior checkpoint retained")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            train_sum["clean_mse"] += clean_error.sum().item()
            train_sum["missing_mse"] += missing_error.sum().item()
            train_sum["consistency_mse"] += (weight * consistency).sum().item()
            train_sum["critical_removed"] += int(critical.sum())
            train_sum["n"] += len(target)
        model.eval()
        val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False,
                                num_workers=args.workers, pin_memory=device.type == "cuda",
                                generator=torch.Generator().manual_seed(args.seed))
        val_sum = dict(missing_mse=0., missing_mae=0., complete_mse=0.,
                       complete_mae=0., n=0)
        with torch.inference_mode():
            for video, target, mask in tqdm(
                    val_loader, desc=f"Epoch {epoch + 1}/{args.epochs} val", mininterval=10):
                video, target, mask = video.to(device), target.to(device), mask.to(device)
                missing = model(video, mask) - target
                complete = model(video) - target
                val_sum["missing_mse"] += missing.square().sum().item()
                val_sum["missing_mae"] += missing.abs().sum().item()
                val_sum["complete_mse"] += complete.square().sum().item()
                val_sum["complete_mae"] += complete.abs().sum().item()
                val_sum["n"] += len(target)
        row = {"epoch": epoch + 1, "seconds": time.monotonic() - epoch_start}
        row.update({"train_" + k: train_sum[k] / train_sum["n"]
                    for k in ("clean_mse", "missing_mse", "consistency_mse")})
        row["train_critical_removed_fraction"] = (train_sum["critical_removed"] /
                                                   train_sum["n"])
        row.update({"val_" + k: val_sum[k] / val_sum["n"] for k in
                    ("missing_mse", "missing_mae", "complete_mse", "complete_mae")})
        score = (row["val_missing_mse"] + row["val_complete_mse"]) / 2
        row["score"] = score
        improved = score < best
        best, stale = (score, 0) if improved else (best, stale + 1)
        stopped = epoch + 1 >= args.min_epochs and stale >= args.patience
        scheduler.step()
        payload = dict(epoch=epoch + 1, model=model.state_dict(), optimizer=optimizer.state_dict(),
                       scheduler=scheduler.state_dict(), best_score=best, stale=stale,
                       early_stopped=stopped, mean=mean, std=std, config=config, metrics=row,
                       torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(),
                       python_rng=random.getstate(),
                       cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else [])
        if improved:
            save_atomic(payload, args.output / "best.pt")
        save_atomic(payload, latest)
        with (args.output / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        elapsed = time.monotonic() - run_start
        eta = elapsed / (epoch + 1 - start) * (args.epochs - epoch - 1) / 3600
        print(f"{row}\nBest={best:.3f}; stale={stale}; ETA to cap={eta:.1f}h", flush=True)
        if stopped:
            print("Early stopping; evaluate best.pt", flush=True)
            break


if __name__ == "__main__":
    main()
