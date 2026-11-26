"""Evaluate the trained R(2+1)D baseline on complete, fixed single clips."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.models.video import r2plus1d_18
from tqdm import tqdm
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'dynamic-master'))
import echonet


class FixedClips(Dataset):
    def __init__(self, base, seed, limit=None):
        self.base, self.seed = base, seed
        self.count = min(limit, len(base)) if limit else len(base)

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        # Same clip for this video regardless of worker count or batch size.
        np.random.seed((self.seed + index) % 2**32)
        clip, ef = self.base[index]
        return clip, ef, self.base.fnames[index]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default=str(ROOT / 'EchoNet-Dynamic'))
    parser.add_argument('--weights', default=str(ROOT / 'echonet_ef_full/best.pt'))
    parser.add_argument('--output', default=str(ROOT / 'outputs/baseline_complete_test'))
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--limit', type=int, help='Smoke check only; omit for the full test set')
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable in this Python environment')
    checkpoint = torch.load(args.weights, map_location='cpu', weights_only=False)
    if checkpoint.get('frames') != 32 or checkpoint.get('period') != 2:
        raise ValueError('Expected the 32-frame, stride-2 baseline checkpoint')
    torch.manual_seed(0)
    model = r2plus1d_18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 1)
    model.load_state_dict({key.removeprefix('module.'): value
                           for key, value in checkpoint['state_dict'].items()})
    model.to(device).eval()
    print(f'Loaded baseline epoch {checkpoint["epoch"]+1}; device={device}', flush=True)
    # The original baseline checkpoint did not store its normalization. Follow
    # its official training-set estimator and original seed; record the values.
    np.random.seed(0)
    mean, std = echonet.utils.get_mean_and_std(
        echonet.datasets.Echo(root=args.data, split='train'))
    base = echonet.datasets.Echo(root=args.data, split='test', target_type='EF',
                                mean=mean, std=std, length=32, period=2, clips=1)
    dataset = FixedClips(base, args.seed, args.limit)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=device.type == 'cuda')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    config = vars(args) | {'checkpoint_epoch': checkpoint['epoch']+1,
                          'mean': mean.tolist(), 'std': std.tolist(),
                          'protocol': 'one fixed random complete clip per test video',
                          'normalization': 'recomputed using official TRAIN estimator, seed=0'}
    (out / 'config.json').write_text(json.dumps(config, indent=2))
    targets, predictions = [], []
    start = time.monotonic()
    with open(out / 'predictions.csv', 'w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['filename', 'clip_seed', 'true_ef', 'predicted_ef'])
        with torch.inference_mode():
            for video, ef, names in tqdm(loader, desc='Baseline complete TEST', mininterval=5):
                pred = model(video.to(device)).flatten().cpu().numpy()
                for name, truth, value in zip(names, ef.tolist(), pred.tolist()):
                    writer.writerow([name, args.seed + len(targets), truth, value])
                    targets.append(truth); predictions.append(value)
                stream.flush()
    y, pred = np.array(targets), np.array(predictions)
    error = pred-y
    mse = mean_squared_error(y, pred)
    nonzero = y != 0
    metrics = dict(n=len(y), partial_test=args.limit is not None,
                   mae=float(mean_absolute_error(y, pred)), mse=float(mse),
                   rmse=float(np.sqrt(mse)), r2=float(r2_score(y, pred)) if len(y)>1 else None,
                   mape_percent=float(np.mean(np.abs(error[nonzero]/y[nonzero]))*100) if nonzero.any() else None,
                   mape_excluded_zero_targets=int((~nonzero).sum()),
                   pearson=float(np.corrcoef(y, pred)[0, 1]) if len(y)>1 and y.std()>0 and pred.std()>0 else None,
                   bias=float(error.mean()), elapsed_seconds=time.monotonic()-start)
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False))
    print(json.dumps(metrics, indent=2), flush=True)
    print(f'Results saved to {out}', flush=True)


if __name__ == '__main__':
    main()
