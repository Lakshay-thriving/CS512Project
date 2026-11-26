"""Full-data EF training. Resume the same command after interruption."""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'dynamic-master')]
import echonet
from src.mamba_ef import MambaEF
from src.missing_frames import make_mask


class Clips(Dataset):
    def __init__(self, base, seed, limit=None, complete_prob=None):
        self.base, self.seed, self.epoch = base, seed, 0
        self.complete_prob = complete_prob
        self.indices = np.random.default_rng(seed).permutation(len(base))
        if limit:
            self.indices = self.indices[:limit]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        # Clip sampling is repeatable across restarts, regardless of worker count.
        seed = (self.seed + self.epoch * 100003 + i) % (2**32)
        np.random.seed(seed)
        clip, ef = self.base[int(self.indices[i])]
        rng = np.random.default_rng(seed)
        ratio = (float(rng.choice([0, .1, .25, .5, .75])) if self.complete_prob is None else
                 0.0 if rng.random() < self.complete_prob else
                 float(rng.choice([.1, .25, .5, .75])))
        pattern = str(rng.choice(['random', 'block']))
        mask = make_mask(32, ratio, pattern, seed)
        return torch.from_numpy(clip), torch.tensor(ef), mask


def save_atomic(payload, path):
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    os.replace(temporary, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default=str(ROOT / 'EchoNet-Dynamic'))
    p.add_argument('--output', default=str(ROOT / 'outputs/mamba_full'))
    p.add_argument('--epochs', type=int, default=45)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--patience', type=int, default=8)
    p.add_argument('--min-epochs', type=int, default=20)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda')
    p.add_argument('--train-limit', type=int)
    p.add_argument('--val-limit', type=int)
    p.add_argument('--random-encoder', action='store_true')
    p.add_argument('--identity-unit-gap', action='store_true')
    p.add_argument('--complete-prob', type=float, default=None,
                   help='Training probability of a complete clip; default uses the original 20%% mixture')
    a = p.parse_args()
    if a.complete_prob is not None and not 0 <= a.complete_prob <= 1:
        p.error('--complete-prob must be between 0 and 1')
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    device = torch.device(a.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Check the server PyTorch installation.')
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    checkpoint = (torch.load(out / 'latest.pt', map_location='cpu', weights_only=False)
                  if (out / 'latest.pt').exists() else None)
    if checkpoint:
        for key in ('seed', 'train_limit', 'val_limit', 'batch_size', 'random_encoder',
                    'identity_unit_gap', 'complete_prob'):
            if checkpoint['config'].get(key) != vars(a)[key]:
                raise ValueError(f'Resume configuration differs: {key}')
        if checkpoint.get('early_stopped'):
            print('This run already early-stopped. Use best.pt for evaluation.'); return
    model = MambaEF(pretrained=not a.random_encoder and checkpoint is None,
                    identity_unit_gap=a.identity_unit_gap).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=.1)
    start, best, stale = 0, float('inf'), 0
    if checkpoint:
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        start, best, stale = checkpoint['epoch'], checkpoint['best_score'], checkpoint['stale']
        mean, std = checkpoint['mean'], checkpoint['std']
    else:
        mean, std = echonet.utils.get_mean_and_std(echonet.datasets.Echo(root=a.data, split='train'))
    datasets = {}
    for split, limit in [('train', a.train_limit), ('val', a.val_limit)]:
        base = echonet.datasets.Echo(root=a.data, split=split, target_type='EF',
                                    mean=mean, std=std, length=32, period=2,
                                    pad=12 if split == 'train' else None)
        datasets[split] = Clips(base, a.seed, limit,
                               a.complete_prob if split == 'train' else None)
    if checkpoint:
        torch.set_rng_state(checkpoint['torch_rng'])
        np.random.set_state(checkpoint['numpy_rng'])
        random.setstate(checkpoint['python_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
    (out / 'config.json').write_text(json.dumps(vars(a), indent=2))
    print(f'Device={device}; train={len(datasets["train"])}; val={len(datasets["val"])}; completed epochs={start}', flush=True)
    run_start = time.monotonic()
    for epoch in range(start, a.epochs):
        epoch_start = time.monotonic()
        datasets['train'].epoch = epoch
        metrics = {}
        for phase in ('train', 'val'):
            training = phase == 'train'
            model.train(training)
            loader = DataLoader(datasets[phase], batch_size=a.batch_size, shuffle=training,
                                num_workers=a.workers, pin_memory=device.type == 'cuda',
                                generator=torch.Generator().manual_seed(a.seed + epoch if training else a.seed))
            squared, absolute, clean_squared, clean_absolute, n = 0., 0., 0., 0., 0
            with torch.set_grad_enabled(training):
                for video, target, mask in tqdm(loader, desc=f'Epoch {epoch+1}/{a.epochs} {phase}', mininterval=10):
                    video, target, mask = video.to(device), target.to(device), mask.to(device)
                    prediction = model(video, mask)
                    error = prediction - target
                    loss = error.square().mean()
                    if not torch.isfinite(loss):
                        raise RuntimeError('Non-finite loss; previous epoch checkpoint retained')
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                        optimizer.step()
                    else:
                        clean_error = model(video) - target
                        clean_squared += clean_error.square().sum().item()
                        clean_absolute += clean_error.abs().sum().item()
                    squared += error.square().sum().item(); absolute += error.abs().sum().item()
                    n += len(target)
            metrics[phase + '_mse'] = squared/n
            metrics[phase + '_mae'] = absolute/n
            if not training:
                metrics['val_complete_mse'] = clean_squared/n
                metrics['val_complete_mae'] = clean_absolute/n
        score = (metrics['val_mse'] + metrics['val_complete_mse']) / 2
        improved = score < best
        best, stale = (score, 0) if improved else (best, stale+1)
        stop = epoch+1 >= a.min_epochs and stale >= a.patience
        scheduler.step()
        payload = dict(epoch=epoch+1, model=model.state_dict(), optimizer=optimizer.state_dict(),
                       scheduler=scheduler.state_dict(), best_score=best, stale=stale, early_stopped=stop,
                       mean=mean, std=std, config=vars(a), metrics=metrics,
                       torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(),
                       python_rng=random.getstate(),
                       cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [])
        if improved:
            save_atomic(payload, out / 'best.pt')
        save_atomic(payload, out / 'latest.pt')
        row = dict(epoch=epoch+1, seconds=time.monotonic()-epoch_start, score=score, **metrics)
        with open(out / 'metrics.jsonl', 'a') as stream:
            stream.write(json.dumps(row)+'\n')
        remaining = (time.monotonic()-run_start)/(epoch+1-start)*(a.epochs-epoch-1)/3600
        print(f'{row}\nSaved latest.pt; best score={best:.3f}; stale={stale}; ETA to cap={remaining:.1f}h', flush=True)
        if stop:
            print('Early stopping. Best model is in best.pt.', flush=True); break


if __name__ == '__main__':
    main()
