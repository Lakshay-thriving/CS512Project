"""Small fixed-clip pilot; not the full-data experiment or a test-set result."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'dynamic-master'))
import echonet
from src.device import get_device
from src.mamba_ef import MambaEF
from src.missing_frames import make_mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--train-size', type=int, default=32)
    parser.add_argument('--val-size', type=int, default=16)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--output', default='outputs/mamba_pilot')
    args = parser.parse_args()
    torch.manual_seed(42)
    np.random.seed(42)
    device = get_device()
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    config = vars(args) | {'seed': 42, 'device': str(device), 'fixed_clips': True}
    (output / 'config.json').write_text(json.dumps(config, indent=2))
    model = MambaEF(pretrained=True).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    cached = {}
    ids = {}
    for split, count in [('train', args.train_size), ('val', args.val_size)]:
        ds = echonet.datasets.Echo(root=str(ROOT / 'EchoNet-Dynamic'), split=split,
                                  target_type='EF', length=32, period=2, mean=0., std=1.)
        indices = np.random.default_rng(42).choice(len(ds), count, replace=False)
        clips, labels = zip(*(ds[int(i)] for i in indices))
        cached[split] = (torch.tensor(np.stack(clips)), torch.tensor(np.array(labels)))
        ids[split] = [ds.fnames[int(i)] for i in indices]
        print(f'Cached {count} fixed {split} clips', flush=True)
    (output / 'patients.json').write_text(json.dumps(ids, indent=2))
    mean = cached['train'][0].mean((0, 2, 3, 4), keepdim=True)
    std = cached['train'][0].std((0, 2, 3, 4), keepdim=True).clamp_min(1e-6)
    cached = {k: ((x - mean) / std, y) for k, (x, y) in cached.items()}

    def evaluate(missing):
        model.eval()
        x, y = cached['val']
        preds = []
        with torch.no_grad():
            for start in range(0, len(x), args.batch_size):
                batch = x[start:start+args.batch_size].to(device)
                masks = torch.stack([make_mask(32, .5 if missing else 0, 'block', seed=i)
                                     for i in range(start, start+len(batch))]).to(device)
                preds.append(model(batch, masks).cpu())
        pred = torch.cat(preds)
        return ((pred-y).square().mean().item(), (pred-y).abs().mean().item())

    with open(output / 'metrics.csv', 'w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['epoch', 'train_mse', 'val_complete_mse', 'val_complete_mae',
                         'val_block50_mse', 'val_block50_mae', 'seconds'])
        complete, missing = evaluate(False), evaluate(True)
        writer.writerow([0, '', *complete, *missing, 0]); stream.flush()
        print(f'Initial val: complete MSE={complete[0]:.2f}, block50 MSE={missing[0]:.2f}', flush=True)
        for epoch in range(1, args.epochs+1):
            start_time = time.monotonic()
            model.train()
            x, y = cached['train']
            order = torch.randperm(len(x))
            total = 0.
            for step, start in enumerate(range(0, len(x), args.batch_size)):
                idx = order[start:start+args.batch_size]
                batch, labels = x[idx].to(device), y[idx].to(device)
                rng = np.random.default_rng(42 + epoch * 1000 + step)
                masks = torch.stack([make_mask(32, float(rng.choice([0., .1, .25, .5, .75])),
                                              str(rng.choice(['random', 'block'])), int(rng.integers(2**31)))
                                     for _ in idx]).to(device)
                optim.zero_grad(set_to_none=True)
                loss = (model(batch, masks) - labels).square().mean()
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite loss')
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                optim.step()
                total += loss.item() * len(idx)
                if step % 8 == 0:
                    print(f'Epoch {epoch}, batch {step+1}: MSE {loss.item():.2f}, grad norm {grad_norm.item():.2f}', flush=True)
            complete, missing = evaluate(False), evaluate(True)
            seconds = time.monotonic() - start_time
            writer.writerow([epoch, total/len(x), *complete, *missing, seconds]); stream.flush()
            print(f'Epoch {epoch}: train={total/len(x):.2f}, val={complete[0]:.2f}, block50={missing[0]:.2f}, {seconds:.1f}s', flush=True)
            torch.save({'epoch': epoch, 'model': model.state_dict(), 'optimizer': optim.state_dict(),
                        'mean': mean, 'std': std, 'config': config}, output / 'checkpoint.pt')
    print('Pilot finished. No test-set videos used.', flush=True)


if __name__ == '__main__':
    main()
